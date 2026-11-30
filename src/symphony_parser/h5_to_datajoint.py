"""Export function for taking the pure h5 dictionary 
parsed by h5_parser's ``parse_h5()`` method and returning
a datajoint compatible dictionary/exporting a datajoint
compatible JSON file. 

Tested across both PATCH and MEA experiments for exact parity
with current JSONs on the NAS, with a few very minor exceptions.

Frame times are now slightly more accurate because of the new
frame_parser code, and backgrounds no longer contain erroneous
hardlinked values. 
"""
from pathlib import Path
import numpy as np
from retinanalysis._config import config
from symphony_parser.h5_parser import parse_h5, TIME_DICT
from datetime import datetime, timedelta, timezone
from warnings import warn
from retinanalysis.preprocessing.raw_data_loader import load_raw_data
from symphony_parser.frame_parser import detect_flips
import json


# Required because old parse_data renames 'preparation' to
# 'preparationType' when creating the _dj JSON. To maintain
# parity with what retinanalysis.database_pop expects and what's
# in the old JSON files, we need to do the same here.
PREP_FIELDS = {
    'bathSolution' : 'bathSolution',
    'preparationType' : 'preparation',
    'region' : 'region',
}

SAMPLE_RATE = 20000

def to_datajoint_json(
    h5_path: Path | str,
    h5_dict: dict | None = None,
    output_dir: Path | str | None = None,
    raw_dir: Path | str | None = None
) -> dict:
    """Generate a datajoint_readable JSON representation from an h5 file.

    Args:
        h5_path (Path | str): h5 path to frame monitor data.
        h5_dict (dict): Dictionary representation of an h5 file parsed using 
            parse_h5() function. 
        output_dir (Path | str): Path where the output json can be written.
            Optional. Default is None.
        raw_dir (Path | str): Path to the raw file directory where .bin Litke
            files are stored. Optional. Default is None.

    Returns:
        Dict: h5 dictionary rearranged to match expected format of a datajoint
            parsable JSON
    """
    if raw_dir is None:
        raw_dir = config.RAW_DIR

    if h5_dict is None:
        h5_dict = parse_h5(h5_path)

    result = {
        'label': None,
        'uuid': None,
        'start_time': None,
        'end_time': None,
        'experimenter': None,
        'institution': None,
        'lab': None,
        'project': None,
        'rig': None,
        'rig_type': None,
        'properties': {},
        'attributes': {},
        'notes': [],
        'animals': [],
    }

    result.update(universal_copy(h5_dict, result.copy()))

    # Elevate properties
    for field in ['experimenter', 'institution', 'lab', 'project', 'rig']:
        if field in h5_dict['properties']:
            result[field] = h5_dict['properties'][field]

    # Move all animal sources into result dict and reshape all sources at once
    for animal in h5_dict['sources']:
        result['animals'].append(reshape_source(animal))

    # Rename all animal['sources'] into animal['preparations']
    # and all preparation['sources'] into preparation['cells']
    for animal in result['animals']:

        for field in ['id', 'description', 'sex', 'age', 'weight', 'darkAdaptation', 'species']:
            if field in animal['properties']:
                animal[field] = animal['properties'][field]

        animal['preparations'] = animal.pop('sources')

        for prep in animal['preparations']:
            for field, prop_key in PREP_FIELDS.items():
                if prop_key in prep['properties']:
                    prep[field] = prep['properties'][prop_key]
            prep['cells'] = prep.pop('sources')
            for cell in prep['cells']:
                if 'type' in cell['properties']:
                    cell['type'] = cell['properties']['type']
                
                del cell['sources']


    # Start epoch reshaping cascade. Each epoch_group is reshaped, which triggers
    # reshaping each block in that group, which triggers reshaping each epoch
    # in that block.
    epoch_groups = []
    for eg in h5_dict['epoch_groups']: #type: ignore
        epoch_groups.append(reshape_epoch_group(eg))

    epoch_groups.sort(key=lambda eg: eg['attributes'][TIME_DICT['startTime']])

    # Pull the raw data into each epoch block
    # Note, not recursing into nested epoch groups (epoch_groups inside other
    # epoch groups) because they don't empirically ever occur. 
    # Checked experiments currently on the NAS as of 08/31/2026, and 0/326 have
    # nested groups.
    for eg in epoch_groups:
        for eb in eg['epoch_blocks']:
            # If there's a datafile, parse the raw bin files for array_id, n_samples,
            # epoch starts and epoch ends. Far and away the slowest step because 
            # epoch starts and ends need the TTL signal which requires parsing the full
            # 400-500GB set of raw .bin files
            if eb['dataFile'] is not None:
                raw_file_path = Path(raw_dir) / eb['dataFile']
                raw_data_container = load_raw_data(str(raw_file_path), ttl_only = True)
                eb['arrayPitch'] = _get_array_pitch(raw_data_container.array_id)
                eb['properties']['array_id'] = raw_data_container.array_id
                eb['properties']['n_samples'] = raw_data_container.n_samples


                # Detect and fix issues with TTL pulses
                starts, ends, dropped_starts, dropped_ends = _match_ttl_to_epochs(
                    epoch_starts = raw_data_container.epoch_starts,
                    epoch_ends = raw_data_container.epoch_ends,
                    epochs = eb['epochs'],
                    sample_rate=SAMPLE_RATE,
                    block_label=eb['dataFile'],
                )

                if dropped_starts or dropped_ends: 
                    warn(
                        f"Found TTL pulse irregularities in {eb['dataFile']}.\n"
                        f"Dropped epoch_starts: {dropped_starts}\n"
                        f"Dropped epoch_ends: {dropped_ends}\n"
                    )

                eb['properties']['epochStarts'] = starts.tolist()
                eb['properties']['epochEnds'] = ends.tolist()


    # Create lookup dicts that associate each cell and prep with their respective UUIDs
    cell_lookup = {}
    prep_lookup = {}
    for animal in result['animals']:
        for prep in animal['preparations']:
            for cell in prep['cells']:
                cell['epoch_groups'] = []
                cell_lookup[cell['uuid']] = cell
                prep_lookup[cell['uuid']] = prep

    # Use cell lookup dict to associate each epoch group with its cell. All
    # epoch groups should be created inside the cell source, NOT the prep source.
    # We don't check for this explicitly as of now, but if blocks were created under
    # prep by accident, open the H5 back up in symphony and manually fix it.
    for eg in epoch_groups:
        # Note, not recursing into nested epoch groups (epoch_groups inside other
        # epoch groups) because they don't empirically ever occur. 
        # Checked experiments currently on the NAS as of 08/31/2026, and 0/326 have
        # nested groups.
        cell_uuid = eg['sourceUuid']
        cell_lookup[cell_uuid]['epoch_groups'].append(eg)

        # Use prep lookup dict to add 'arrayPitch' to the prep level
        for eb in eg['epoch_blocks']:
            if 'arrayPitch' in eb:
                prep_lookup[cell_uuid]['arrayPitch'] = eb['arrayPitch']
                break

    # Set rig type by looking for 'arrayPitch', which only gets set
    # if there is a 'datafile'
    if any('arrayPitch' in prep for prep in prep_lookup.values()):
        result['rig_type'] = 'MEA' 
    else:
        result['rig_type'] = 'PATCH'

    # Set label using experiment name from h5 filename. Previous parser
    # accidentally pulled all 'experiment' level data from animal source[0]
    # instead of the actual experiment attrs. Experiment level doesn't actually
    # have a 'label' attr, but datajoint expects it now.
    label = Path(h5_path).stem
    result['label'] = label

    if output_dir is not None:
        sanitized = _json_sanitize(result)
        output_path = Path(output_dir) / f'{result["label"]}.json'
        with open(output_path, 'w') as json_file:
            json.dump(sanitized, json_file, allow_nan=False)

    return result

def reshape_source(
    source_dict: dict
):

    result = {
        'label' : None,
        'uuid' : None,
        'attributes' : {},
        'start_time' : None,
        'keywords' : [],
        'resources' : {},
        'properties' : {},
        'notes' : [],
        'sources' : [],
    }

    result.update(universal_copy(source_dict, result.copy()))

    # Recursively reshape sub-sources
    reshaped_sources = []
    for source in source_dict['sources']:
        reshaped_sources.append(reshape_source(source))

    result['sources'] = reshaped_sources
    
    return result

def reshape_epoch_group(eg_dict: dict) -> dict:

    result = {
        'label': None,
        'uuid': None,
        'start_time': None,
        'end_time': None,
        'attributes': {},
        'sourceUuid': None,
        'keywords': [],
        'properties': {},
        'resources': {},
        'notes': [],
        'epoch_blocks': [],
        'epoch_groups': [],   # nested epoch groups
    }


    result.update(universal_copy(eg_dict, result))

    if 'source_uuid' in eg_dict:
        result['sourceUuid'] = eg_dict['source_uuid']

    # Process epoch blocks
    for block in eg_dict['epoch_blocks']:
        result['epoch_blocks'].append(reshape_epoch_block(block))

    # Recurse through remaining epoch groups
    for group in eg_dict['epoch_groups']:
        result['epoch_groups'].append(reshape_epoch_group(group))


    return result

def reshape_epoch_block(eb_dict: dict) -> dict | None:

    if len(eb_dict.get('epochs', {})) == 0: #type: ignore
        return None

    result = {
        'label' : None,
        'protocolID' : None,
        'uuid': None,
        'start_time': None,
        'end_time': None,
        'dataFile': None,
        'attributes': {},
        'keywords' : [],
        'properties': {},
        'parameters': {},
        'resources': {},
        'notes': [],
        'epochs' : [],
    }

    result.update(universal_copy(eb_dict, result.copy()))

    if 'protocolParameters' in eb_dict:
        result['parameters'] = eb_dict['protocolParameters'].copy()

    if 'resources' in eb_dict:
        result['resources'] = {}
        for key in eb_dict['resources']:
            resource = eb_dict['resources'][key]
            if resource['name'] == 'protocolSource':
                result['resources'][resource['name']] = resource['data']

    if 'dataFileName' in result['properties']:
        raw_name = result['properties']['dataFileName']
        assert isinstance(raw_name, str)
        exp_name, bin_file = raw_name.split('\\')
        result['dataFile'] = exp_name + '/' + bin_file.replace('.bin', '/')

    # Recurse into epochs
    for epoch in eb_dict['epochs']:
        result['epochs'].append(reshape_epoch(epoch, result['parameters']))

    result['epochs'].sort(key=lambda ep: ep['attributes'][TIME_DICT['startTime']])

    # Pull frame times from each epoch into a list of lists inside the
    # epoch_block properties
    result['properties']['frameTimesMs'] = [
        ep['properties'].get('frameTimesMs', None) for ep in result['epochs']
    ]

    # An epoch whose first entry is not the t=0 anchor had a frame monitor deadband:
    # the trigger fired before Stage started presenting, so the stimulus starts late
    # by that much. Warn once per block -- per epoch would be overwhelming, this ran
    # at 7.7% of epochs in 20260506C. Epochs with no frame monitor at all are skipped
    # here; that is a different failure and would need its own check.
    late = [ft[0] for ft in result['properties']['frameTimesMs'] if ft and ft[0] != 0.0] #type: ignore
    if late:
        warn(f"{result['dataFile']} {result['protocolID']}: {len(late)}/"
            f"{len(result['epochs'])} epochs start late, up to {max(late):.0f} ms "
            "-- stimulus onset is frameTimesMs[0], not 0")

    # Set epoch block level frameTimesMs to None if all epoch level fts are None
    if all(ft is None for ft in result['properties']['frameTimesMs']): #type: ignore
        result['properties']['frameTimesMs'] = None

    return result


def reshape_epoch(
    epoch_dict: dict,
    epoch_block_params: dict,
) -> dict:

    result = {
        'label': None,
        'uuid': None,
        'start_time' : None,
        'end_time' : None,
        'frameTimesMs': None,
        'attributes': {},
        'keywords': [],
        'properties': {},
        'parameters': {},
        'responses': {},
        'backgrounds': {},
        'stimuli': {},
        'notes': [],
    }

    result.update(universal_copy(epoch_dict, result.copy()))

    if 'protocolParameters' in epoch_dict:
        result['parameters'] = epoch_dict['protocolParameters'].copy()

    span_config = parse_data_config_spans(epoch_dict)

    # Merge in the epoch_block parameters like the old code did
    merged_params = epoch_block_params.copy()
    merged_params.update(result['parameters'])

    # Device config is merged last, flattened across devices so later devices win on
    # colliding keys ('ndfs', 'lightPath'). In practice this means that devices with 
    # the first name alphabetically (Frame Monitor comes before Green LED) have these
    # properties written to the epoch at the top epoch['properties'] level,  while
    # the accurate per-device values are stored at the result['backgrounds'] level, which
    # is NOT imported by Datajoint. If you want access to more than one device's 
    # ndf configurator setting, we will need to change datajoint_pop.py to ingest 'backgrounds'
    for device_config in span_config.values():
        for key, value in device_config.items():
            if key not in result['properties']:
                merged_params[key] = value


    # Sort parameter dict alphabetically
    result['parameters'] = dict(sorted(merged_params.items()))

    # Prase the 'responses' group
    fm_group = None
    fm_device = None
    if 'responses' in epoch_dict:
        for key in epoch_dict['responses']: #type: ignore
            response = epoch_dict['responses'][key] #type: ignore
            device_name = _strip_uuid(key)
            result['responses'][device_name] = response['attributes'].copy() #type: ignore
            result['responses'][device_name]['h5path'] = response['path']

            # Pull frame monitor group for parsing
            if ('Frame' in key) and ('data' in response): #type: ignore
                fm_group = response
                fm_device = device_name

    # Parse frame monitor flips
    if fm_group is not None:
        fm_trace = fm_group['data'] #type: ignore
        sample_rate = fm_group['attributes']['sampleRate']
        flip_times, frame_idx, _ = detect_flips(fm_trace, sample_rate, f_cutoff = 120.0)

        # The frame monitor parsing is a bit of a mess. Current parser prepends a
        # 0 frame time only to pattern mode runs (ask Dragos for details) and not
        # others. This parser will prepend a 0 to all runs, pattern or video mode,
        # as long as the first detected flip is more than 0.5 of a frame away and
        # less than 2.5 frames away. This applies a 0 consistently across devices, but
        # it also guards against issues where the trigger from the frame monitor
        # fired early (see early datafiles in 20260506C) so the first actual frame
        # from Stage is 50 to 500ms late relative to the Symphony frame monitor recording.
        # Note that the 2.5 frame cutoff is arbitrary. If the deadband lasts less than that
        # we will prepend a 0 accidentally. But this hasn't happened in my testing and
        # the deadband is more rare than a dropped frame.

        # For a more detailed breakdown than this already insane comment please ask Dragos.
        if flip_times.size >= 2:
            period = np.polyfit(frame_idx, flip_times,1)[0]
            if (flip_times[0] > 0.5*period and flip_times[0] < 2.5*period):
                flip_times = np.concatenate([[0.0], flip_times])

        result['frameTimesMs'] = flip_times.tolist()
        result['properties']['frameTimesMs'] = flip_times.tolist()

    # Parse 'backgrounds'
    if 'backgrounds' in epoch_dict:
        for key in epoch_dict['backgrounds']: #type: ignore
            background = epoch_dict['backgrounds'][key] #type: ignore
            device_name = _strip_uuid(key)
            bg_attrs = background['attributes'].copy() #type: ignore
            bg_attrs.update(span_config.get(device_name, {}))
            result['backgrounds'][device_name] = bg_attrs

    # Parse 'stimuli' group
    if 'stimuli' in epoch_dict:
        for key in epoch_dict['stimuli']: #type: ignore
            stimulus = epoch_dict['stimuli'][key] #type: ignore
            result['stimuli'][_strip_uuid(key)] = stimulus['attributes'].copy() #type: ignore
            result['stimuli'][_strip_uuid(key)]['h5path'] = stimulus['path']


    return result

def universal_copy(h5_group_dict: dict, result: dict) -> dict:

    # Elevate relevant attributes
    for key in result:
        if key in h5_group_dict['attributes']:
            result[key] = h5_group_dict['attributes'][key]
    
    # Elevate universal properties
    for key in ['attributes', 'properties', 'keywords']:
        if key in h5_group_dict:
            result[key] = h5_group_dict[key].copy()

    # Pull start/creation and end times into datetime
    result.update(convert_time_entries(h5_group_dict['attributes']))

    # Convert notes
    if 'notes' in h5_group_dict:
        result['notes'] = rearrange_notes(h5_group_dict['notes'])

    return result

def convert_time_entries(attrs_dict: dict):
    result = dict()

    # convert dotnet ticks and offset to datetime
    if TIME_DICT['creationTime'] in attrs_dict:
        start_ticks = attrs_dict[TIME_DICT['creationTime']]
        start_offset = attrs_dict[TIME_DICT['creationOffset']]
    else:
        start_ticks = attrs_dict[TIME_DICT['startTime']]
        start_offset = attrs_dict[TIME_DICT['startOffset']]

    assert isinstance(start_ticks, int)
    assert isinstance(start_offset, float)
    result['start_time'] = ticks_to_datetime(start_ticks, start_offset)
    end_time = parse_end_time(attrs_dict)
    if end_time is not None:
        result['end_time'] = parse_end_time(attrs_dict)

    return result


def ticks_to_datetime(ticks: int, offset_hours:float=0.0) -> str:
    """Convert dotNetTicks + dotNetOffset values into a datetime object
    with the appropriate format used by retinanalysis datajoint parser.

    Args:
        ticks: integer dotNet ticks
        offset_hours: floating point dotNet offset in hours

    Returns:
        datetime string with format "%m/%d/%Y %H:%M:%S:%f"
    """
    # Start with .NET base datetime (Jan 1, 0001) and add ticks
    date_time = datetime(1, 1, 1) + timedelta(microseconds=ticks // 10)

    # Apply timezone offset in hours
    time_zone = timezone(timedelta(hours=offset_hours))
    date_time = date_time.replace(tzinfo=time_zone)

    return date_time.strftime("%m/%d/%Y %H:%M:%S:%f")

def parse_end_time(attrs: dict) -> str | None:
    """End time for a node, or None if Symphony never closed it.

    A session that was aborted or crashed leaves a node with no endTime attrs at all --
    ticks and offset go missing together. Seen at epoch group and epoch block level
    (2026-07-02_E has one of each); start times are never absent, so those stay a hard
    requirement. parse_data records None for these, so matching it keeps _dj parity.

    Args:
        attrs: parsed attributes of an experiment, epoch group, epoch block or epoch.
    """
    end_ticks = attrs.get(TIME_DICT['endTime'])
    if end_ticks is None:
        return None

    end_offset = attrs[TIME_DICT['endOffset']]
    assert isinstance(end_ticks, int)
    assert isinstance(end_offset, float)
    return ticks_to_datetime(end_ticks, end_offset)

def rearrange_notes(ls_notes: dict) -> list:
    """Helper function for parsing the 'notes' Dataset contained in all levels
    of the Symphony H5. Each entry in the notes dataset has 'text' and 'time' 
    fields, and the time field has 'ticks' (dotNet ticks) and 'offsetHours' also
    dotNet, indicating time zone offset).

    Args:
        notes_dataset: 'notes' h5py.Dataset object from inside a Symphony H5 group. 

    Returns:
        list of dicts, with one dict per note in the notes Dataset
    """

    notes_list = []
    for entry in ls_notes:
        note = {
            'text': entry['text'],
            'time_ticks' : entry['time']['ticks'],
            'time_offsetHours' : entry['time']['offsetHours'],
            'datetime': ticks_to_datetime(
                int(entry['time']['ticks']),
                float(entry['time']['offsetHours'])
            ),
        }
        notes_list.append(note)

    return notes_list

def get_h5_path(exp_name: str) -> Path:
    """Helper function for pulling h5 path from experiment name
    using currently active retinanalysis.config.H5_DIR. File must be
    named 'exp_name.h5' and must exist in the H5_DIR.

    Lives here rather than in h5_parser because h5_parser deliberately depends on
    nothing but h5py and the stdlib -- it takes a path and does not know how paths
    are resolved on this machine. This module already imports config.

    Args:
        exp_name: string representing an experiment such as '20260506C'

    Raises:
        FileNotFoundError if H5_DIR/exp_name.h5 doesn't exist
    """
    path = Path(config.H5_DIR) / f'{exp_name}.h5'
    if not path.is_file():
        raise FileNotFoundError(
            f'{path} does not exist.'
        )

    return path

def _strip_uuid(string:str):
    """Helper function for stripping the 5-section alphanumeric UUID
    from a device or group name in the H5.
    """
    return '-'.join(string.split('-')[:-5])

def _get_array_pitch(array_id: int) -> str:
    """Hardcoded helper function for getting electrode pitch from array id.
    This is apparently standard Litke numbering (all < 1501 = 60um, etc.)

    Args:
        array_id: integer array ID. In Rieke lab we mostly use ID 504, which
            has 512 electrodes and a 60um pitch.

    Returns:
        electrode pitch as a string
    """
    if array_id < 1501:
        pitch = '60um'
    elif array_id < 3501:
        pitch = '30um'
    else:
        pitch = '120um'
    return pitch

def _json_sanitize(val):
    """Recursively sanitize all values inside a dictionary so they don't choke JSON.dump.
    This essentially involves replacing any 'NaN' or 'Inf' values with None.
    """
    if isinstance(val, dict):
        return {k: _json_sanitize(v) for k, v in val.items()}
    elif isinstance(val, list):
        return [_json_sanitize(v) for v in val]
    elif isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
        return None
    else:
        return val

def _match_ttl_to_epochs(
    epoch_starts: np.ndarray,
    epoch_ends: np.ndarray,
    epochs: list[dict],
    sample_rate: float = SAMPLE_RATE,
    block_label: str = '',
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """Helper function for dropping errant TTL pulses. Only fires when the result of the 
    analysis is absolutely unambiguous. Otherwise returns the raw values from the TTL trace.

    Args:
        epoch_starts (ndarray): Raw epoch start values in samples (20Khz)
        epoch_ends (ndarray): Raw epoch end values in samples (20Khz)
        epochs (list[dict]): List of epoch dics from parse_epochs above
        sample_rate (float): Sample rate of the recording
        block_label (str): epoch block label to use for error handling and warnings.
    Returns:
        matched_starts (ndarray): Epoch starts after filtering for bad triggers
        matched_ends (ndarray): Epoch ends after filtering for bad triggers
        dropped_starts (list[int]): Indices of any dropped epoch starts
        dropped_ends (list[int]): Indices of any dropped epoch ends
    """

    TOLERANCE = 25 # ms
    LATENCY_SCREEN = 50 # ms
    GAP = 50 #ms
    MAJORITY = 0.6 # percentage

    if len(epochs) == 0 or len(epoch_starts)==0:
        return epoch_starts, epoch_ends, [], []

    candidates = []
    for start in epoch_starts:
        for end in epoch_ends:
            if end <= start:
                continue
            else:
                candidates.append((end-start)/sample_rate*1000)
                break
    
    if not candidates:
        warn(
            'WARNING: Unable to resolve TTL ambiguity for '
            f'epoch block {block_label} - returning raw starts and ends with no drops.\n'
            "REASON: No epoch ends found."
        )
        return epoch_starts, epoch_ends, [], []

    missing = any(
        x is None
        for epoch in epochs
        for x in [
            epoch['parameters'].get('preTime', None),
            epoch['parameters'].get('stimTime',None),
            epoch['parameters'].get('tailTime', None)
        ]
    )

    epoch_starts_ms = epoch_starts/sample_rate*1000
    epoch_ends_ms = epoch_ends/sample_rate*1000

    # Derive expected duration for each epoch
    expected_ms = []
    if not missing:
    # If all epochs have pre_time, stim_time and tail_time, can use these
    # values to get an estimated epoch duration
        for idx, epoch in enumerate(epochs):
            pre_time = epoch['parameters'].get('preTime', None) #type: ignore
            stim_time = epoch['parameters'].get('stimTime', None) #type: ignore
            tail_time = epoch['parameters'].get('tailTime', None) #type: ignore

            expected_ms.append(pre_time+stim_time+tail_time)

        latencies = []
        for candidate in candidates:
            closest_window = np.argmin([np.abs(candidate-window) for window in expected_ms])
            residual = expected_ms[closest_window] - candidate
            if residual > LATENCY_SCREEN or residual < -LATENCY_SCREEN:
                continue
            else:
                latencies.append(residual)

        if not latencies:
            warn(
                'WARNING: Unable to resolve TTL ambiguity for '
                f'epoch block {block_label} - returning raw starts and ends with no drops.\n'
                f'REASON: No pulse duration within {LATENCY_SCREEN}ms of any expected window.'
            )
            return epoch_starts, epoch_ends, [], []
        else:
            latency = np.median(latencies)

    else:
    # If pre_time, stim_time, or tail_time are missing, assume a constant
    # epoch duration and base calculations off of this.
        sorted_candidates = np.sort(candidates)
        groups = np.split(sorted_candidates, np.flatnonzero(np.diff(sorted_candidates)>GAP)+1)
        best = np.argmax([len(x) for x in groups])
        if len(groups[best]) / len(candidates) < MAJORITY: 
            warn(
                'WARNING: Unable to resolve TTL ambiguity for '
                f'epoch block {block_label} - returning raw starts and ends with no drops.\n'
                'REASON: TTL pulse durations do not form a single identifiable window.'
            )

            return epoch_starts, epoch_ends, [], []

        expected_ms = np.full(len(epochs), np.median(groups[best]))
        latency = 0.0


    # Set target window size, accountign for latency
    target = [window - latency for window in expected_ms]

    # This is really tough to follow but essential. We iterate over every 
    # epoch and keep only those pairs of epoch_start -> epoch_end that are 
    # within accepted tolerance. At every stage, if we can't unambiguously
    # resolve which end belongs with each start, we bail out and return the
    # unaltered starts and ends list. This should fix issues with erroneaous
    # TTL pulses in the middle or end of a run, but ONLY when it's extremely
    # clear which pulses are right.
    dropped_starts = []
    dropped_ends = []
    si = ei = j = 0
    while j < len(target):
        if si >= len(epoch_starts_ms):
            warn(
                'WARNING: Unable to resolve TTL ambiguity for '
                f'epoch block {block_label} - returning raw starts and ends with no drops.\n'
                'REASON: Ran out of TTL starts before epochs.'
            )
            return epoch_starts, epoch_ends, [], []

        start = epoch_starts_ms[si]
        while ei < len(epoch_ends_ms) and epoch_ends_ms[ei] <= start:
            dropped_ends.append(ei)
            ei += 1

        while (ei < len(epoch_ends_ms)) and (epoch_ends_ms[ei] - start < target[j]-TOLERANCE):
            dropped_ends.append(ei)
            ei += 1

        if ei >= len(epoch_ends_ms):
            warn(
                'WARNING: Unable to resolve TTL ambiguity for '
                f'epoch block {block_label}\n'
                'REASON: Ran out of TTL ends before epochs.'
            )
            return epoch_starts, epoch_ends, [], []

        duration = epoch_ends_ms[ei] - start

        if duration <= target[j] + TOLERANCE:
            si += 1
            ei += 1
            j += 1

        else:
            dropped_starts.append(si)
            si += 1

    while si < len(epoch_starts_ms):
        dropped_starts.append(si)
        si += 1

    while ei < len(epoch_ends_ms):
        dropped_ends.append(ei)
        ei += 1

    matched_starts = np.delete(epoch_starts, dropped_starts)
    matched_ends = np.delete(epoch_ends, dropped_ends)

    return matched_starts, matched_ends, dropped_starts, dropped_ends

def parse_data_config_spans(epoch_dict) -> dict:
    """Parse device configuration settings contained in the dataConfigurationSpans
    property of the background property inside each epoch. We keep devices in backgrounds
    and dataConfigurationSpans holds important info like 'micronsPerPixel' and 'ndfs'.

    Only the span node matching the background's device name is taken here, controller
    and port nodes (HEKA/Nidac, ao0, doport1, etc.) are ignored.

    Only the first span is read, matching parse_data and keeping parity with the _dj
    JSONs already on the NAS. This is a parity choice, not a claim that the other spans
    are redundant: an epoch can carry multiple spans with genuinely different values, so
    the later ones are being discarded here, not merely absent. L1 keeps every span, in
    index order, so anything that needs the full configuration history reads it there.

    Measured across four experiments: 5 of ~28,600 span groups carry more than one span.

    Config is kept namespaced by device because keys collide across devices: 'ndfs' and
    'lightPath' exist on both an LED and the LightCrafter Stage, and which NDFs are
    installed where is real experimental metadata. Callers that need the flat _dj-style
    parameter dict should merge these in device order and accept that later devices win.

    Args:
        epoch: h5py.Group object for an individual Symphony H5 epoch

    Returns:
        dict mapping device name to that device's configuration dict
    """
    result = {}
    if 'backgrounds' not in epoch_dict:
        return result

    for bg_key in epoch_dict['backgrounds']: #type: ignore
        device_name = _strip_uuid(bg_key)
        background = epoch_dict['backgrounds'][bg_key]
        if 'dataConfigurationSpans' not in background: #type: ignore
            continue
        spans = background['dataConfigurationSpans'] #type: ignore

        if not spans:
            continue

        # The first span wins. This basically never bites, but it's worth knowing
        # because there is at least one run of LEDSawTooth where the filter wheel
        # was changed mid-epoch. That epoch has two settings (FW05 for the first 6
        # seconds and FW40 for the last 1 second). Using 'first wins' logic maintains
        # parity with current Datajoint JSONs on the NAS
        result[device_name] = spans[0]['devices'].get(device_name, {})

    return result

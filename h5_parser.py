"""H5 parsing functions for converting Symphony HDF5 files
into a dictionary that mirrors the structure of the H5 as closely
as possible. Names, nesting, and grouping follow the file, and there
is no UUID stripping or datettime standardization, renaming of fields,
or elevating fields to the top of a given database level (e.g. 'attrs -> uuid'
is not elevated to top level 'uuid' property).

Hardlinks are not followed. Symphony stores back-references as hardlinks at
every level (epoch -> epochBlock, source -> parent, background -> device, etc.),
so this parser reads a known set of children at each level rather than iterating
everything it finds. 
"""
import h5py
from typing import Any
from pathlib import Path
import numpy as np

# Translating between convoluted names in H5 file and simple versions
# that we use in our JSON dict
TIME_DICT = {
    'creationOffset' : 'creationTimeDotNetDateTimeOffsetOffsetHours',
    'creationTime' : 'creationTimeDotNetDateTimeOffsetTicks',
    'startOffset' : 'startTimeDotNetDateTimeOffsetOffsetHours',
    'startTime' : 'startTimeDotNetDateTimeOffsetTicks',
    'endOffset' : 'endTimeDotNetDateTimeOffsetOffsetHours',
    'endTime' : 'endTimeDotNetDateTimeOffsetTicks',
}


def parse_h5(h5_path: str | Path) -> dict:
    """Core function that parses a single experiment's H5 file into a dictionary.
    This is the top level parser: it creates a dictionary that is meant to be used
    with to_datajoint_json() and to_symphonydata_json().

    Note that the returned dict is NOT JSON-serializable: response 'data' is kept as a numpy
    array, since it exists to be analysed rather than written out. If you want to export this
    to JSON convert response['data']['quantity'] to a list.

    Blocks containing zero epochs are omitted, and a count of them is printed.

    Args:
        h5_path: path to the h5 file to parse.

    Returns:
        dictionary representation of the h5 file
    """
    result: dict[str, Any] = {
        'attributes': {},
        'properties': {},
        'sources': [],
        'epoch_groups': [],
    }

    with h5py.File(h5_path, 'r') as f:
        exp_key = [k for k in f.keys() if k.startswith('experiment-')][0]
        experiment = f[exp_key]
        assert isinstance(experiment, h5py.Group)

        # Parse attributes
        attrs = parse_attrs(experiment)
        result['attributes'] = attrs

        # Parse properties into dictionary
        if 'properties' in experiment:
            result['properties'] = parse_attrs(experiment['properties']) #type: ignore 

        if 'devices' in experiment:
            result['devices'] = []
            for key in experiment['devices']: #type: ignore
                result['devices'].append(parse_attrs(experiment['devices'][key])) #type: ignore

        # Parse notes if there are any
        if 'notes' in experiment:
            result['notes'] = []
            result['notes'] = parse_notes(experiment['notes']) #type: ignore 

        animal_container = experiment['sources']
        assert isinstance(animal_container, h5py.Group)
        
        # Start recursive cascade through sources. Each level (animal, prep, cell)
        # has certain properties that datajoint expects at the top level, so we manually
        # elevate those.
        animals = []
        for key in animal_container:
            # returns a dictionary with 'sources'
            animals.append(parse_source(animal_container[key])) #type: ignore 

        result['sources'] = animals
        
        # Start epoch parsing cascade. We parse each epoch_group, which triggers
        # parsing each block in that group, which triggers parsing each epoch
        # in that block.
        epoch_groups = []
        for key in experiment['epochGroups']: #type: ignore
            eg = parse_epoch_group(experiment['epochGroups'][key]) #type: ignore
            epoch_groups.append(eg)

        epoch_groups.sort(key=lambda eg: eg['attributes'][TIME_DICT['startTime']])

        result['epoch_groups'] = epoch_groups

        # parse_epoch_block returns None for a block with no epochs, so those vanish here
        # and we print a helpful message for the use so they know which blocks were dropped
        h5_blocks = sum(len(experiment['epochGroups'][key].get('epochBlocks', {})) #type: ignore
                        for key in experiment['epochGroups']) #type: ignore
        dropped = h5_blocks - sum(len(eg['epoch_blocks']) for eg in epoch_groups)
        if dropped:
            print(f'{Path(h5_path).stem}: dropped {dropped} of {h5_blocks} epoch blocks (no epochs)')


    return result


def parse_source(source: h5py.Group) -> dict:
    """Helper function that parses Symphony H5 'sources' Animal, Preparation,
    and Cell. The function parses sub-sources recursively, so only Animal level
    must be submitted.

    Args:
        source: h5py.Group object for a Symphony H5 source (animal, prep, cell).

    Returns:
        dict with all properties and attributes parset from Symphony H5 source group
    """
    result: dict[str, Any] = {
        'attributes' : {},
        'properties' : {},
        'sources' : [],
    }

    attrs = parse_attrs(source)
    result['attributes'] = attrs

    # Parse keywords if they exist (usually no)
    if 'keywords' in attrs:
        result['keywords'] = attrs['keywords']

    # Parse properties into a dict
    if 'properties' in source:
        result['properties'] = parse_attrs(source['properties']) #type: ignore 

    # Parse notes into nested dict
    if 'notes' in source:
        result['notes'] = []
        result['notes'] = parse_notes(source['notes']) #type: ignore 

    # Parse sub-sources recursively. If animal, subsource is prep, if prep
    # subsource is cell. Cells have no sub-sources.
    if 'sources' in source:
        for key in source['sources']: #type: ignore 
            child = source['sources'][key] #type: ignore 
            result['sources'].append(parse_source(child)) #type: ignore 

    return result

def parse_epoch_group(epoch_group: h5py.Group) -> dict:
    """Helper function that parses Symphony H5 'epoch group' group. These groups
    should all be contained inside the Cell source, but all epoch_groups are parsed
    regardless.

    Args:
        epoch_group: h5py.Group object for a Symphony H5 epoch_group

    Returns:
        dict with all properties and attributes parset from H5 epoch
    """
    result: dict[str, Any] = {
        'attributes': {},
        'properties': {},
        'epoch_blocks': [],
        'epoch_groups': [],   # nested epoch groups
        'source_uuid': None,
        'source_label': None,
    }

    attrs = parse_attrs(epoch_group)
    result['attributes'] = attrs 

    # Add source UUID and Label from parent epoch_group
    # This technically breaks with the 'pure' h5 parser idea,
    # but it contains critical info without requiring that we
    # reparse the same source over and over.
    source_attrs = parse_attrs(epoch_group['source']) #type: ignore
    result['source_uuid'] = source_attrs['uuid'] 
    result['source_label'] = source_attrs['label']

    # Parse keywords if they exist (usually no)
    if 'keywords' in attrs:
        result['keywords'] = attrs['keywords']

    # Parse notes into nested dict
    if 'notes' in epoch_group:
        result['notes'] = []
        result['notes'] = parse_notes(epoch_group['notes']) #type: ignore

    # Parse propeties into dict
    if 'properties' in epoch_group:
        result['properties'] = parse_attrs(epoch_group['properties']) #type: ignore

    # Recurse into epoch blocks
    if 'epochBlocks' in epoch_group:
        for key in epoch_group['epochBlocks']: #type: ignore
            eb = epoch_group['epochBlocks'][key] #type: ignore
            block = parse_epoch_block(eb) #type: ignore
            if block is not None:
                result['epoch_blocks'].append(block)

    # Sort epoch_blocks by start time
    result['epoch_blocks'].sort(key=lambda eb: eb['attributes'][TIME_DICT['startTime']])

    # Recurse into nested Epoch Groups (should always be empty)
    if 'epochGroups' in epoch_group:
        for key in epoch_group['epochGroups']: #type: ignore
            eg = epoch_group['epochGroups'][key] #type: ignore
            result['epoch_groups'].append(parse_epoch_group(eg)) #type: ignore

    return result


def parse_epoch_block(epoch_block: h5py.Group):
    """Helper function that parses Symphony H5 'epoch block' group. Every epoch group
    will have one or more epoch blocks inside it. 

    Args:
        epoch_block: h5py.Group object for a Symphony H5 epoch block

    Return:
        dict with all properties and attributes parset from H5 epoch block
        or None if the block contains zero epochs.
    """
    if len(epoch_block.get('epochs', {})) == 0: #type: ignore
        return None

    result: dict[str, Any] = {
        'attributes': {},
        'properties': {},
        'protocolParameters': {},
        'epochs' : [],
    }

    # Parse attributes
    attrs = parse_attrs(epoch_block)
    result['attributes'] = attrs

    # Parse keywords if they exist (usually no)
    if 'keywords' in attrs:
        result['keywords'] = attrs['keywords']

    # Parse properties into dict
    if 'properties' in epoch_block:
        result['properties'] = parse_attrs(epoch_block['properties']) #type: ignore

    # Parse protocolParameters into 'parameters' dict
    if 'protocolParameters' in epoch_block:
        result['protocolParameters'] = parse_attrs(epoch_block['protocolParameters']) #type: ignore

    # Parse notes to nested dict
    if 'notes' in epoch_block:
        result['notes'] = []
        result['notes'] = parse_notes(epoch_block['notes']) #type: ignore

    if 'resources' in epoch_block:
        result['resources'] = {}
        for key in epoch_block['resources']: #type: ignore
            result['resources'][key] = parse_utf8_resource(epoch_block['resources'][key]) #type: ignore

    # Parse all epochs inside this epoch_block
    if 'epochs' in epoch_block:
        for key in epoch_block['epochs']: #type: ignore
            epoch = epoch_block['epochs'][key] #type: ignore
            result['epochs'].append(parse_epoch(epoch)) #type: ignore

    # Sort epochs dict by start_time
    result['epochs'].sort(key=lambda ep: ep['attributes'][TIME_DICT['startTime']])

    return result

def parse_epoch(
    epoch: h5py.Group,
) -> dict:
    """Helper function that parses Symphony H5 'epoch' group. Every epoch block 
    will have one or more epochs inside it. 

    Args:
        epoch: h5py.Group object for a Symphony H5 epoch

    Return:
        dict with all properties and attributes parset from H5 epoch
    """
    result: dict[str, Any] = {
        'attributes': {},
        'properties': {},
        'protocolParameters': {},
    }

    # Parse attributes
    attrs = parse_attrs(epoch)
    result['attributes'] = attrs

    # Parse keywords if they exist (usually no)
    if 'keywords' in attrs:
        result['keywords'] = attrs['keywords'] #type: ignore

    # Parse epoch properties into a dict
    if 'properties' in epoch:
        result['properties'] = parse_attrs(epoch['properties']) #type: ignore

    # Parse protocol Parameters into a 'properties' dict inside the epoch
    if 'protocolParameters' in epoch:
        result['protocolParameters'] = parse_attrs(epoch['protocolParameters']) #type: ignore

    if 'responses' in epoch:
        result['responses'] = {}
        for key in epoch['responses']: #type: ignore
            response = epoch['responses'][key] #type: ignore
            result['responses'][key] = parse_data_group(response) #type: ignore
            result['responses'][key]['path'] = response.name
            result['responses'][key]['data'] = response['data']['quantity'] #type: ignore
            result['responses'][key]['units'] = clean_dtypes(response['data'][0]['units']) #type: ignore

    # Parse 'backgrounds'
    if 'backgrounds' in epoch:
        result['backgrounds'] = {}
        for key in epoch['backgrounds']: #type: ignore
            background = epoch['backgrounds'][key] #type: ignore
            result['backgrounds'][key] = parse_data_group(background) #type: ignore

    # Parse 'stimuli' group
    if 'stimuli' in epoch:
        result['stimuli'] = {}
        for key in epoch['stimuli']: #type: ignore
            stimulus = epoch['stimuli'][key] #type: ignore
            result['stimuli'][key] = parse_data_group(stimulus) #type: ignore
            result['stimuli'][key]['path'] = stimulus.name

    if 'notes' in epoch:
        result['notes'] = []
        result['notes'] = parse_notes(epoch['notes']) #type: ignore

    return result

def parse_attrs(group: h5py.Group):
    """Helper function to clean and convert HDF5 Group attrs into
    a dictionary.
    """
    return {clean_dtypes(key): clean_dtypes(val) for key, val in group.attrs.items()}

def parse_data_group(h5_group: h5py.Group):
    result = {
        'attributes': {},
        'dataConfigurationSpans': None,
    }

    attrs = parse_attrs(h5_group)
    result['attributes'] = attrs

    if 'dataConfigurationSpans' in h5_group:
        result['dataConfigurationSpans'] = parse_data_config_spans(h5_group) 

    if 'parameters' in h5_group:
        result['parameters'] = parse_attrs(h5_group['parameters']) #type: ignore

    return result



def parse_data_config_spans(h5_group: h5py.Group) -> list[dict]:
    """Parse device configuration settings contained in the dataConfigurationSpans

    Args:
        h5_group: h5py.Group object found in each epoch under 'backgrounds',
        'stimuli', and 'responses' 

    Returns:
        List of spans as dictionaries, each with its own metadata plus a 'devices'
        dict
    """

    spans = []
    for key in h5_group['dataConfigurationSpans']: #type: ignore
        span = h5_group['dataConfigurationSpans'][key] #type: ignore
        spans.append(
            {
                **parse_attrs(span), 'devices': { #type: ignore
                dev: parse_attrs(span[dev]) for dev in span #type: ignore
                }, 
            }
        )
    spans.sort(key=lambda s: s['index'])

    return spans

def parse_notes(notes_dataset: h5py.Dataset) -> list:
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
    for entry in notes_dataset[:]:
        note = {
            'text': entry['text'].decode('UTF-8'),
            'time' : {'ticks': int(entry['time']['ticks']),
                    'offsetHours': float(entry['time']['offsetHours'])}
            }
        notes_list.append(note)
    return notes_list

def clean_dtypes(val):
    """Helper function for decoding and sanitizing the data types contained in
    the Symphony H5. The outputs are meant to prevent issues writing the final
    data to a JSON.

    Args:
        val: data of type np.bytes_, np.floating, np.integer, np.ndarray or 
            h5py.Empty

    Returns:
        val: data sanitized into UTF-8, float, int, list, or None, respectively
    """
    if isinstance(val, np.bytes_):
        return val.decode('UTF-8')

    elif isinstance(val, np.floating):
        return float(val)

    elif isinstance(val, np.integer):
        return int(val)

    elif isinstance(val, np.ndarray):
        return [clean_dtypes(d) for d in val]

    elif isinstance(val, h5py.Empty):
        return None

    else:
        return val

def parse_utf8_resource(resource: h5py.Group) -> dict:
    """Helper function that pulls and decodes only the
    'protocolSource' resource that we're saving to the H5 now,
    and only saves the 'name' and 'uti' (byte encoding) of other
    resources. Basically all of them will be matlab byte stream
    encoded using arrayToByteStream(), which makes them a pain to
    decode in python.

    Args:
        resource: h5py Group object containing an epoch 'resource'

    Returns:
        dict keyed by resource name that containes {'name', 'data',
        and 'uti'} with 'data' == None unless name == 'protocolSource'
    """

    result = dict()
    result['name'] = clean_dtypes(resource.attrs['name'])
    result['uti'] = clean_dtypes(resource.attrs['uti'])

    if result['name'] == "protocolSource":
        raw_data = resource["data"][:] #type: ignore
        result['data'] = raw_data.tobytes().decode("utf-8") #type: ignore
    else:
        result['data'] = None

    return result



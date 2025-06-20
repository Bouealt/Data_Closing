import re


def camel_to_snake(name: str) -> str:
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()

def filter_class_to_snake_key(class_name: str) -> str:
    """
    Convert a filter class name (e.g. PedestrianCrossingFilter)
    to its default filter_key (e.g. have_pedestrian_crossing).
    """
    # Remove possible trailing "Filter"
    if class_name.endswith('Filter'):
        class_name = class_name[:-6]
    # Insert underscores between lower-upper transitions, lowercase everything
    s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', class_name)
    s2 = re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1)
    key = 'have_' + s2.lower()
    return key


def ordinal_encoding(values: list, ordering: list) -> list:
    """
    Returns the ordinal index of every input value.
    """
    # Write code here
    map = {v:i for i,v in enumerate(ordering)}
    return [map[v] for v in values]
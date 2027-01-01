class EvidenceError(ValueError):
    """The supplied evidence does not establish a supported execution state."""


def require(condition, detail):
    if not condition:
        raise EvidenceError(detail)


def raw_address(address):
    return (
        address.to_str(is_user_friendly=False).upper() if address is not None else None
    )

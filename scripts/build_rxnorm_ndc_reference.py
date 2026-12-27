from pathlib import PurePosixPath

RELEASE_MD5 = "cd240fc9655dcd2cb54b1e185f3d8702"


def _rrf_rows(archive, name, columns):
    members = [member for member in archive.namelist() if PurePosixPath(member).name == name]
    if len(members) != 1:
        raise ValueError(f"Expected exactly one {name} archive member.")
    with archive.open(members[0]) as handle:
        for line in handle:
            fields = line.rstrip(b"\r\n").split(b"|")
            if len(fields) != columns + 1 or fields[-1]:
                raise ValueError(f"Unexpected RRF field count in {name}.")
            yield fields

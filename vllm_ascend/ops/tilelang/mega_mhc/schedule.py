# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded 32-Cube schedules. Shape metadata only, no device imports."""

from typing import NamedTuple


class Plan(NamedTuple):
    kernel: str
    args: tuple[int, ...]
    extra: int = 0
    prefix: int = 0
    scratch: int = 0
    planes: int = 1
    tail: int = 0


# Static keys carry T and the per-wave heights. Dynamic keys carry only
# the grid count and the smaller height, with T inferred from the inputs.
_WAVES = {
    292: Plan("single", (292, 12), extra=8),
    320: Plan("single", (320, 12), extra=4),
    372: Plan("single", (372, 12)),
    384: Plan("single", (384, 12)),
    388: Plan("single", (388, 16), extra=12),
    400: Plan("single", (400, 16)),
    416: Plan("single", (416, 16)),
    432: Plan("single", (432, 16)),
    448: Plan("single", (448, 16)),
    452: Plan("single", (452, 16), extra=12),
    464: Plan("single", (464, 16)),
    480: Plan("single", (480, 16)),
    496: Plan("single", (496, 16)),
    508: Plan("single", (508, 16), extra=4),
    512: Plan("single", (512, 16)),
    516: Plan("paired", (516, 8, 12, 2), extra=4),
    528: Plan("paired", (528, 8, 12, 3), extra=12),
    576: Plan("paired", (576, 8, 12, 1), extra=4),
    636: Plan("paired", (636, 8, 12, 8), extra=4),
    640: Plan("paired", (640, 8, 12, 8)),
    644: Plan("paired", (644, 12, 12, 1), extra=4),
    656: Plan("paired", (656, 12, 12, 4), extra=16),
    704: Plan("paired", (704, 12, 12, 2), extra=16),
    764: Plan("paired", (764, 12, 12, 8), extra=4),
    768: Plan("paired", (768, 12, 12, 8)),
    772: Plan("paired", (772, 12, 16, 4), extra=12),
    784: Plan("paired", (784, 12, 16, 4)),
    800: Plan("paired", (800, 12, 16, 1), extra=12),
    816: Plan("paired", (816, 12, 16, 2), extra=24),
    832: Plan("paired", (832, 12, 16, 2), extra=8),
    848: Plan("paired", (848, 12, 16, 31), extra=20),
    864: Plan("paired", (864, 12, 16, 1), extra=4),
    880: Plan("paired", (880, 12, 16, 8), extra=16),
    896: Plan("paired", (896, 12, 16, 8)),
    900: Plan("paired", (900, 16, 16, 29), extra=28),
    912: Plan("partial", (912, 2)),
    928: Plan("paired", (928, 16, 16, 1)),
    944: Plan("paired", (944, 16, 16, 2), extra=16),
    960: Plan("paired", (960, 16, 16, 2)),
    976: Plan("partial", (976, 2)),
    992: Plan("paired", (992, 16, 16, 1)),
    1008: Plan("paired", (1008, 16, 16, 8), extra=16),
    1020: Plan("paired", (1020, 16, 16, 8), extra=4),
    1024: Plan("double", (1024, 2)),
    1028: Plan("bands", (1028, 20, 20, 2), extra=12),
    1032: Plan("bands", (1032, 20, 20, 2), extra=8),
    1040: Plan("repeated", (1040, 20, 20, 2)),
    1056: Plan("bands", (1056, 20, 20, 3), extra=24),
    1080: Plan("repeated", (1080, 20, 20, 1)),
    1100: Plan("bands", (1100, 20, 20, 4), extra=20),
    1104: Plan("bands", (1104, 20, 20, 4), extra=16),
    1120: Plan("repeated", (1120, 20, 20, 4)),
    1144: Plan("bands", (1144, 20, 20, 1), extra=16),
    1152: Plan("bands", (1152, 20, 20, 1), extra=8),
    1160: Plan("repeated", (1160, 20, 20, 1)),
    1188: Plan("bands", (1188, 20, 20, 2), extra=12),
    1196: Plan("bands", (1196, 20, 20, 2), extra=4),
    1200: Plan("repeated", (1200, 20, 20, 2)),
    1232: Plan("bands", (1232, 20, 20, 1), extra=8),
    1240: Plan("repeated", (1240, 20, 20, 1)),
    1248: Plan("bands", (1248, 20, 20, 8), extra=32),
    1276: Plan("bands", (1276, 20, 20, 8), extra=4),
    1280: Plan("repeated", (1280, 20, 20, 8)),
    1296: Plan("bands", (1296, 20, 24, 2), extra=24),
    1300: Plan("bands", (1300, 20, 24, 2), extra=20),
    1320: Plan("repeated", (1320, 20, 24, 2)),
    1344: Plan("bands", (1344, 20, 24, 1), extra=20),
    1352: Plan("bands", (1352, 20, 24, 1), extra=12),
    1364: Plan("repeated", (1364, 20, 24, 1)),
    1392: Plan("bands", (1392, 20, 24, 8), extra=16),
    1400: Plan("bands", (1400, 20, 24, 8), extra=8),
    1404: Plan("bands", (1404, 20, 24, 8), extra=4),
    1408: Plan("repeated", (1408, 20, 24, 8)),
    1440: Plan("repeated", (1440, 24, 24, 2)),
    1456: Plan("bands", (1456, 24, 24, 31), extra=32),
    1488: Plan("balanced", (1488, 24, 24, 1)),
    1500: Plan("bands", (1500, 24, 24, 8), extra=36),
    1508: Plan("bands", (1508, 24, 24, 8), extra=28),
    1512: Plan("bands", (1512, 24, 24, 8), extra=24),
    1520: Plan("bands", (1520, 24, 24, 8), extra=16),
    1536: Plan("repeated", (1536, 24, 24, 8), prefix=256),
    1540: Plan("bands", (1540, 24, 28, 2), extra=20),
    1552: Plan("bands", (1552, 24, 28, 2), extra=8),
    1560: Plan("repeated", (1560, 24, 28, 2)),
    1568: Plan("bands", (1568, 24, 28, 31), extra=44),
    1600: Plan("bands", (1600, 24, 28, 1), extra=12),
    1612: Plan("repeated", (1612, 24, 28, 1)),
    1620: Plan("bands", (1620, 28, 28, 1), extra=4),
    1624: Plan("repeated", (1624, 28, 28, 1)),
    1664: Plan("repeated", (1664, 24, 28, 8)),
    1680: Plan("repeated", (1680, 28, 28, 2)),
    1728: Plan("bands", (1728, 28, 28, 1), extra=8),
    1736: Plan("repeated", (1736, 28, 28, 1)),
    1740: Plan("repeated", (1740, 28, 32, 1)),
    1792: Plan("dynamic", (2, 24), planes=2),
    1796: Plan("bands", (1796, 28, 32, 2), extra=4),
    1800: Plan("repeated", (1800, 28, 32, 2)),
    1808: Plan("dynamic", (2, 28), planes=2),
    1856: Plan("repeated", (1856, 32, 32, 1)),
    1860: Plan("repeated", (1860, 28, 32, 1)),
    1920: Plan("repeated", (1920, 28, 32, 8)),
    1984: Plan("dynamic", (2, 28), planes=2),
    2032: Plan("dynamic", (2, 28), planes=2),
    2040: Plan("dynamic", (2, 28), planes=2),
    2044: Plan("bands", (2044, 32, 32, 8), extra=4),
    2048: Plan("pulse", (2, 28), planes=2),
    2052: Plan("planes", (3, 20), scratch=3072, planes=3),
    2056: Plan("planes", (3, 20), scratch=3072, planes=3, tail=8),
    2064: Plan("planes", (3, 20), scratch=3072, planes=3),
    2304: Plan("planes", (3, 20), scratch=3072, planes=3),
    2312: Plan("planes", (3, 24), scratch=3072, planes=3, tail=4),
    2576: Plan("planes", (3, 24), scratch=3072, planes=3, tail=4),
    2688: Plan("planes", (3, 24), scratch=3072, planes=3),
    2692: Plan("bands", (2692, 20, 24, 2), extra=36),
    3024: Plan("planes", (3, 28), scratch=3072, planes=3),
    3068: Plan("bands", (3068, 24, 24, 8), extra=4),
    3072: Plan("retain", (), scratch=3072),
    3328: Plan("repeated", (3328, 24, 28, 8)),
    3840: Plan("repeated", (3840, 28, 32, 8)),
    3984: Plan("bands", (3984, 32, 32, 3), extra=48),
    4080: Plan("edge", (4080, 32, 32, 8), extra=16),
    4096: Plan("repeated", (4096, 32, 32, 8)),
    4992: Plan("repeated", (4992, 24, 28, 8)),
    5120: Plan("bands", (5120, 28, 28, 4), extra=32),
    5376: Plan("repeated", (5376, 28, 28, 8)),
    5760: Plan("repeated", (5760, 28, 32, 8)),
    6128: Plan("edge", (6128, 32, 32, 8), extra=16),
    6144: Plan("repeated", (6144, 24, 24, 8)),
    7168: Plan("repeated", (7168, 28, 28, 8)),
    8176: Plan("edge", (8176, 32, 32, 8), extra=16),
    8192: Plan("repeated", (8192, 32, 32, 8)),
    8320: Plan("repeated", (8320, 24, 28, 8)),
    8960: Plan("repeated", (8960, 28, 28, 8)),
    9216: Plan("repeated", (9216, 24, 24, 8)),
    9600: Plan("repeated", (9600, 28, 32, 8)),
    9984: Plan("repeated", (9984, 24, 28, 8)),
    10224: Plan("edge", (10224, 32, 32, 8), extra=16),
    10240: Plan("repeated", (10240, 32, 32, 8)),
    11264: Plan("bands", (11264, 28, 32, 4), extra=16),
    11520: Plan("repeated", (11520, 28, 32, 8)),
    11648: Plan("repeated", (11648, 24, 28, 8)),
    12272: Plan("edge", (12272, 32, 32, 8), extra=16),
    12288: Plan("repeated", (12288, 24, 24, 8)),
    12544: Plan("repeated", (12544, 28, 28, 8)),
    13312: Plan("repeated", (13312, 24, 28, 8)),
    13440: Plan("repeated", (13440, 28, 32, 8)),
    14320: Plan("edge", (14320, 32, 32, 8), extra=16),
    14336: Plan("repeated", (14336, 28, 28, 8)),
    15360: Plan("repeated", (15360, 28, 32, 8)),
    16368: Plan("edge", (16368, 32, 32, 8), extra=16),
    16384: Plan("repeated", (16384, 32, 32, 8)),
}


def select(tokens: int, *, is_pr: bool = False) -> Plan | None:
    if not 1 <= tokens <= 288:
        return _WAVES.get(tokens)
    # One AIV per activation plus one per 16 Sinkhorn matrices must fit
    # in a single wave of 64. Four K partitions keep the projection busy.
    if is_pr and tokens <= 60:
        return Plan("parallel", (4 if tokens <= 24 else 8, 4, 1))
    batch = (tokens + 63) // 64
    if tokens <= 24:
        return Plan("split", (12, 16, batch))
    if tokens <= 96:
        return Plan("row", (12, 4, batch))
    if tokens <= 176:
        return Plan("packed", (11, 2, batch))
    # At most 16 row tiles with two K partitions still fit on 32 Cubes.
    if is_pr and tokens <= 192:
        return Plan("packed", (12, 2, batch))
    return Plan("row", (9, 1, batch))

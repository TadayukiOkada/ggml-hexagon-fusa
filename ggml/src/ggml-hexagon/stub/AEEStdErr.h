#pragma once

typedef int AEEResult;

#define AEE_SUCCESS            0
#define AEE_EFAILED            1
#define AEE_ENOMEMORY          0x00000002
#define AEE_EVERSIONNOTSUPPORT 0x00000004
#define AEE_EBADSTATE          0x0000000A
#define AEE_EBADPARM           0x0000000E
#define AEE_EUNSUPPORTED       0x00000014
#define AEE_EUNSUPPORTEDAPI    0x00000014
#define AEE_EWOULDBLOCK        0x00000018
#define AEE_EEXPIRED           0x00000019
#define AEE_EUNABLETOLOAD      0x0000001A
#define AEE_EALREADY           0x0000001A
#define AEE_EITEMBUSY          0x00000020
#define AEE_EBUFFERTOOSMALL    0x00000026
#define AEE_EINTERRUPTED       46
#define AEE_EBADSIZE           0x0000004D
#define AEE_EOFFSET            0x80000400

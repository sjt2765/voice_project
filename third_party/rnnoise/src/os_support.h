#ifndef RNNOISE_OS_SUPPORT_H
#define RNNOISE_OS_SUPPORT_H

/*
 * RNNoise v0.2's generic vector implementation includes the Opus internal
 * os_support.h, but that header is not shipped in the RNNoise release.
 * The generic RNNoise path only needs OPUS_CLEAR, so provide the equivalent
 * definition locally for the Windows/MSVC build.
 */
#include <string.h>

#ifndef OPUS_CLEAR
#define OPUS_CLEAR(dst, n) (memset((dst), 0, (n) * sizeof(*(dst))))
#endif

#endif

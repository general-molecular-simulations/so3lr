// The attention's gather-path kernels that keep no filters for the backward (attn.cc's KEEP_NONE:
// the backward builds them again), compiled apart from the rest of attn.cc: in its translation
// unit they changed GCC's inlining of the other kernels (attn.cc, ATTN_KEEP_NONE_TU).
#define ATTN_KEEP_NONE_TU 1
#include "attn.cc"

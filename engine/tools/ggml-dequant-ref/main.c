/* CPU ggml oracle. stdin is packed blocks, stdout is little-endian f32.
 * Usage: ggml-dequant-ref GGML_TYPE_ID ELEMENT_COUNT < blocks > values
 */
#include "ggml.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static int fail(const char * message) {
    fprintf(stderr, "ggml-dequant-ref: %s\n", message);
    return EXIT_FAILURE;
}

static int parse_uint(const char * arg, unsigned long long * value) {
    char * end;
    errno = 0;
    *value = strtoull(arg, &end, 10);
    return *arg >= '0' && *arg <= '9' && *end == '\0' && errno == 0;
}

int main(int argc, char ** argv) {
    unsigned long long id, count;
    if (argc != 3 || !parse_uint(argv[1], &id) || id >= GGML_TYPE_COUNT ||
            !parse_uint(argv[2], &count) || count > INT64_MAX || count > SIZE_MAX / sizeof(float)) {
        return fail("usage: ggml-dequant-ref GGML_TYPE_ID ELEMENT_COUNT < blocks > values");
    }

    const enum ggml_type type = (enum ggml_type) id;
    const struct ggml_type_traits * traits = ggml_get_type_traits(type);
    if (!traits->to_float && type != GGML_TYPE_F32) {
        return fail("type has no CPU to_float routine");
    }
    if (count % (uint64_t) traits->blck_size != 0) {
        return fail("element count must be a whole number of ggml blocks");
    }

#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(_fileno(stdout), _O_BINARY) == -1) {
        return fail("could not open binary stdin/stdout");
    }
#endif

    // Process bounded batches of complete blocks. malloc provides alignment for ggml's C structs.
    const size_t batch_blocks = 256;
    const size_t block_elems = (size_t) traits->blck_size;
    const size_t block_bytes = traits->type_size;
    unsigned char * src = malloc(batch_blocks * block_bytes);
    float * dst = malloc(batch_blocks * block_elems * sizeof(float));
    const char * error = NULL;
    if (!src || !dst) {
        error = "allocation failed";
    } else {
        for (size_t remaining = (size_t) count / block_elems; remaining > 0;) {
            size_t blocks = remaining < batch_blocks ? remaining : batch_blocks;
            size_t elems = blocks * block_elems;
            if (fread(src, block_bytes, blocks, stdin) != blocks) {
                error = "could not read the requested number of blocks";
                break;
            }
            const void * output = src; // ggml F32 has no to_float callback. Copy its bytes as-is.
            if (traits->to_float) {
                traits->to_float(src, dst, (int64_t) elems);
                output = dst;
            }
            if (fwrite(output, sizeof(float), elems, stdout) != elems) {
                error = "could not write decoded values";
                break;
            }
            remaining -= blocks;
        }
    }
    free(dst);
    free(src);
    if (!error && (fgetc(stdin) != EOF || ferror(stdin))) {
        error = "stdin must contain exactly the requested blocks";
    }
    if (!error && fflush(stdout) == EOF) {
        error = "could not flush decoded values";
    }
    return error ? fail(error) : EXIT_SUCCESS;
}

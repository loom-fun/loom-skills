// Diagnostic (probe-gap experiment, not for merge): Loom's full next-token logit rows after fixed prompts, through the Gufo bundle.
//   probe_dump PACKAGE_DIR PRESET IN.bin OUT.bin
// IN.bin: int32 n_seq, then per sequence int32 len, int32 ids[len].
// OUT.bin: per sequence two records {int32 width, float row[width]}: the prefill path (one prefill of all len tokens, its last row)
//   and the decode path (a prefill of len-1 tokens, then the last token as one decode step).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "loom_text_embed.h"

static void die(const char* what, loom_text_embed_t* e) {
  fprintf(stderr, "probe_dump: %s: %s\n", what, e ? loom_text_embed_error(e) : "");
  exit(2);
}

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: probe_dump PACKAGE_DIR PRESET IN.bin OUT.bin\n"); return 2; }
  FILE* in = fopen(argv[3], "rb");
  if (!in) { perror(argv[3]); return 2; }
  int32_t n_seq;
  if (fread(&n_seq, 4, 1, in) != 1) return 2;
  char error[2048] = {0};
  loom_text_embed_options_ex_t options;
  memset(&options, 0, sizeof(options));
  options.struct_size = sizeof(options);
  options.base.model_path = argv[1];
  options.base.rows = 1;
  if (argv[2][0] && strcmp(argv[2], "-") != 0) options.base.preset = argv[2];
  const char* mb = getenv("KL_MEMORY_BYTES");
  if (mb && *mb) options.base.memory_bytes = strtoull(mb, NULL, 10);
  options.logits = 1;
  loom_text_embed_t* e = NULL;
  if (loom_text_embed_open_ex(&options, &e, error, sizeof(error))) { fprintf(stderr, "open: %s\n", error); return 3; }
  loom_text_embed_info_t info;
  loom_text_embed_info(e, &info);
  loom_text_embed_logits_info_t li;
  loom_text_embed_logits_info(e, &li);
  if (!li.enabled || !li.width) { fprintf(stderr, "logits not enabled (supported=%u)\n", li.supported); return 3; }
  fprintf(stderr, "probe_dump: %s; context %u prefill %u width %u; %d sequences\n", info.model_id, info.context_capacity,
          info.prefill_capacity, li.width, n_seq);
  char body[1024];
  snprintf(body, sizeof(body), "{\"model\":\"%s\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":0,\"logits\":true}",
           info.model_id);
  int32_t* scratch = malloc(sizeof(int32_t) * (info.context_capacity ? info.context_capacity : 65536));
  size_t cnt = 0;
  loom_text_embed_request_t* request = NULL;
  if (loom_text_embed_chat_prepare(e, body, strlen(body), scratch, info.context_capacity, &cnt, &request)) die("chat_prepare", e);
  float* row = malloc(sizeof(float) * li.width);
  FILE* out = fopen(argv[4], "wb");
  const uint32_t r0 = 0;
  for (int s = 0; s < n_seq; ++s) {
    int32_t len;
    if (fread(&len, 4, 1, in) != 1) return 2;
    int32_t* tk = malloc(sizeof(int32_t) * (size_t)len);
    if (fread(tk, 4, (size_t)len, in) != (size_t)len) return 2;
    for (int mode = 0; mode < 2; ++mode) {
      size_t got = 0;
      loom_text_embed_row_end(e, r0);
      loom_text_embed_row_reset(e, r0);
      if (loom_text_embed_row_begin(e, r0, request, (uint64_t)len + 16, 1)) die("row_begin", e);
      if (mode == 0) {
        if (loom_text_embed_row_prefill(e, r0, tk, (size_t)len)) die("row_prefill", e);
      } else {
        if (loom_text_embed_row_prefill(e, r0, tk, (size_t)len - 1)) die("row_prefill", e);
        if (loom_text_embed_decode_batch_tokens(e, &r0, 1, &tk[len - 1])) die("decode_batch_tokens", e);
      }
      if (loom_text_embed_row_logits(e, r0, row, li.width, &got)) die("row_logits", e);
      int32_t w = (int32_t)got;
      fwrite(&w, 4, 1, out);
      fwrite(row, 4, got, out);
    }
    free(tk);
    fprintf(stderr, "probe_dump: sequence %d (%d tokens) done\n", s, len);
  }
  fclose(out);
  loom_text_embed_request_free(request);
  loom_text_embed_close(e);
  return 0;
}

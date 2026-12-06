// Loom's next-token distributions on fixed tokens, teacher-forced, for the KL accuracy gate (loom-kb topic benchmark, "KL accuracy gate").
//   kl_dump PACKAGE_DIR PRESET IN.bin OUT.bin MODE
// built against libloom_text_embed (loom-gufo-extension, ABI 2 logits readback) and run through the Gufo bundle's loader.
// IN.bin (kl_ref.py loom-input): int32 n_chunk, n_ctx, first, K, n_pos; int32 tokens[n_chunk][n_ctx];
//   then n_pos records {int32 chunk, int32 pos, int32 ids[K]}: the positions to score (logits at pos predict tokens[pos+1])
//   and the reference's top-K token ids there. Records are sorted by (chunk, pos).
// MODE decode: per chunk one row: prefill tokens[0..first] (the prefill path), then teacher-force every later token one
//   decode epoch at a time (decode_batch_tokens: the decode path), reading the logit row of every position.
// MODE prefill: every scored position p is its own fresh prefill of tokens[0..p] (one prefill call, as a served prompt), its
//   last row read: the prefill path at every scored position (score fewer positions: kl_ref.py loom-input --stride).
// OUT.bin: per record float logq[K] (natural log-softmax of Loom's row at the reference ids), float logq_tail (log of the
//   mass outside those ids), int32 argmax, float logq_next (tokens[pos+1]), float logq_argmax. Exit 0 when every record was written.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "loom_text_embed.h"

static void die(const char* what, loom_text_embed_t* e) {
  fprintf(stderr, "kl_dump: %s: %s\n", what, e ? loom_text_embed_error(e) : "");
  exit(2);
}

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

// one record from a logit row: log-softmax in double over the row (ids the head lacks hold <= -1e38: no mass)
static void emit(FILE* out, const float* row, size_t width, const int32_t* ids, int K, int32_t next) {
  double mx = -INFINITY;
  size_t am = 0;
  for (size_t i = 0; i < width; ++i)
    if (row[i] > mx) { mx = row[i]; am = i; }
  double s = 0;
  for (size_t i = 0; i < width; ++i)
    if (row[i] > -1e30f) s += exp((double)row[i] - mx);
  const double lse = mx + log(s);
  float rec[1024 + 4];
  double in = 0;
  for (int k = 0; k < K; ++k) {
    const double lq = (ids[k] >= 0 && (size_t)ids[k] < width && row[ids[k]] > -1e30f) ? (double)row[ids[k]] - lse : -1e30;
    rec[k] = (float)lq;
    in += lq > -700 ? exp(lq) : 0;
  }
  const double tail = 1.0 - in;
  rec[K] = (float)(tail > 1e-30 ? log(tail) : -69.0);
  int32_t a = (int32_t)am;
  memcpy(&rec[K + 1], &a, 4);
  rec[K + 2] = (float)((next >= 0 && (size_t)next < width) ? (double)row[next] - lse : -1e30);
  rec[K + 3] = (float)(mx - lse);
  if (fwrite(rec, 4, (size_t)K + 4, out) != (size_t)K + 4) { fprintf(stderr, "kl_dump: write failed\n"); exit(2); }
}

int main(int argc, char** argv) {
  if (argc < 6) {
    fprintf(stderr, "usage: kl_dump PACKAGE_DIR PRESET IN.bin OUT.bin decode|prefill\n");
    return 2;
  }
  const int prefill_mode = strcmp(argv[5], "prefill") == 0;
  FILE* in = fopen(argv[3], "rb");
  if (!in) { perror(argv[3]); return 2; }
  int32_t h[5];
  if (fread(h, 4, 5, in) != 5) { fprintf(stderr, "short header\n"); return 2; }
  const int n_chunk = h[0], n_ctx = h[1], first = h[2], K = h[3], n_pos = h[4];
  if (K > 1024) { fprintf(stderr, "K %d > 1024\n", K); return 2; }
  int32_t* tokens = malloc(sizeof(int32_t) * (size_t)n_chunk * n_ctx);
  if (fread(tokens, 4, (size_t)n_chunk * n_ctx, in) != (size_t)n_chunk * n_ctx) { fprintf(stderr, "short tokens\n"); return 2; }
  int32_t* recs = malloc(sizeof(int32_t) * (size_t)n_pos * (K + 2));
  if (fread(recs, 4, (size_t)n_pos * (K + 2), in) != (size_t)n_pos * (K + 2)) { fprintf(stderr, "short records\n"); return 2; }
  fclose(in);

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
  double t0 = now();
  if (loom_text_embed_open_ex(&options, &e, error, sizeof(error))) { fprintf(stderr, "open: %s\n", error); return 3; }
  loom_text_embed_info_t info;
  loom_text_embed_info(e, &info);
  loom_text_embed_logits_info_t li;
  loom_text_embed_logits_info(e, &li);
  if (!li.enabled || !li.width) { fprintf(stderr, "logits not enabled (supported=%u)\n", li.supported); return 3; }
  fprintf(stderr, "kl_dump: %s opened in %.1f s; context %u prefill %u width %u; %d chunks x %d, %d positions, K %d, mode %s\n",
          info.model_id, now() - t0, info.context_capacity, info.prefill_capacity, li.width, n_chunk, n_ctx, n_pos, K, argv[5]);
  char body[1024];
  snprintf(body, sizeof(body),
           "{\"model\":\"%s\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"temperature\":0,\"logits\":true}", info.model_id);
  int32_t* scratch = malloc(sizeof(int32_t) * (info.context_capacity ? info.context_capacity : 65536));
  size_t cnt = 0;
  loom_text_embed_request_t* request = NULL;
  if (loom_text_embed_chat_prepare(e, body, strlen(body), scratch, info.context_capacity, &cnt, &request)) die("chat_prepare", e);
  float* row = malloc(sizeof(float) * li.width);
  FILE* out = fopen(argv[4], "wb");
  if (!out) { perror(argv[4]); return 2; }
  const uint32_t r0 = 0;
  size_t got = 0;
  double tw = now();
  int done = 0;
  for (int i = 0; i < n_pos;) {
    const int c = recs[(size_t)i * (K + 2)];
    const int32_t* tk = tokens + (size_t)c * n_ctx;
    if (prefill_mode) {
      const int p = recs[(size_t)i * (K + 2) + 1];
      loom_text_embed_row_end(e, r0);
      loom_text_embed_row_reset(e, r0);
      if (loom_text_embed_row_begin(e, r0, request, (uint64_t)p + 16, 1)) die("row_begin", e);
      if (loom_text_embed_row_prefill(e, r0, tk, (size_t)p + 1)) die("row_prefill", e);
      if (loom_text_embed_row_logits(e, r0, row, li.width, &got)) die("row_logits", e);
      emit(out, row, got, recs + (size_t)i * (K + 2) + 2, K, tk[p + 1]);
      ++i;
    } else {
      // one chunk: prefill through `first`, then force every token to the chunk's last scored position
      loom_text_embed_row_end(e, r0);
      loom_text_embed_row_reset(e, r0);
      if (loom_text_embed_row_begin(e, r0, request, (uint64_t)n_ctx + 16, 1)) die("row_begin", e);
      if (loom_text_embed_row_prefill(e, r0, tk, (size_t)first + 1)) die("row_prefill", e);
      int pos = first;
      while (i < n_pos && recs[(size_t)i * (K + 2)] == c) {
        const int p = recs[(size_t)i * (K + 2) + 1];
        while (pos < p) {
          const int32_t t = tk[pos + 1];
          if (loom_text_embed_decode_batch_tokens(e, &r0, 1, &t)) die("decode_batch_tokens", e);
          ++pos;
        }
        if (pos != p) { fprintf(stderr, "kl_dump: position %d before %d in chunk %d (records unsorted)\n", p, pos, c); return 2; }
        if (loom_text_embed_row_logits(e, r0, row, li.width, &got)) die("row_logits", e);
        emit(out, row, got, recs + (size_t)i * (K + 2) + 2, K, tk[p + 1]);
        ++i;
      }
    }
    if (++done % 64 == 0 || i == n_pos)
      fprintf(stderr, "kl_dump: %d/%d positions, %.1f s\n", i, n_pos, now() - tw);
  }
  fclose(out);
  loom_text_embed_request_free(request);
  loom_text_embed_close(e);
  fprintf(stderr, "kl_dump: done %d positions in %.1f s\n", n_pos, now() - tw);
  return 0;
}

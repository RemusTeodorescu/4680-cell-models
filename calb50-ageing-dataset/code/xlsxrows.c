
/* xlsxrows: read the XML of one worksheet on stdin and write each row as doubles on stdout.
   usage: xlsxrows NCOL ; per row: flag (1 if column A holds a string, i.e. a header row), then NCOL values
   (numbers as numbers, shared strings as their index, empty cells as NaN). */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static char *find(char *s, char *e, const char *n) { return memmem(s, (size_t)(e - s), n, strlen(n)); }
int main(int argc, char **argv) {
    int ncol = atoi(argv[1]);
    size_t cap = 1 << 25, len = 0;
    char *buf = malloc(cap + 1);
    double *row = malloc(sizeof(double) * (ncol + 1));
    static char obuf[1 << 20]; setvbuf(stdout, obuf, _IOFBF, sizeof obuf);
    int eof = 0;
    while (!eof) {
        size_t n = fread(buf + len, 1, cap - len, stdin);
        if (n == 0) eof = 1;
        len += n; buf[len] = 0;
        char *end = buf + len, *p = buf, *done = buf;
        for (;;) {
            char *rs = find(p, end, "<row");
            if (!rs) { done = (end - p > 8) ? end - 8 : p; break; }
            char *gt = memchr(rs, '>', (size_t)(end - rs));
            if (!gt) { done = rs; break; }
            if (gt[-1] == '/') { p = gt + 1; done = p; continue; }
            char *re = find(gt, end, "</row>");
            if (!re) { done = rs; break; }
            for (int i = 0; i <= ncol; i++) row[i] = NAN;
            row[0] = 0;
            char *q = gt + 1;
            for (;;) {
                char *c = find(q, re, "<c ");
                if (!c) break;
                char *te = memchr(c, '>', (size_t)(re - c));
                if (!te) break;
                char *r = find(c, te, "r=\"");
                int col = -1;
                if (r) { r += 3; col = 0; while (*r >= 'A' && *r <= 'Z') { col = col * 26 + (*r - 'A' + 1); r++; } col -= 1; }
                int is_s = find(c, te, "t=\"s\"") != NULL;
                if (te[-1] == '/') { q = te + 1; continue; }
                char *ce = find(te, re, "</c>");
                if (!ce) break;
                char *v = find(te, ce, "<v>");
                if (v && col >= 0 && col < ncol) row[col + 1] = strtod(v + 3, NULL);
                if (col == 0 && is_s) row[0] = 1;
                q = ce + 4;
            }
            fwrite(row, sizeof(double), ncol + 1, stdout);
            p = re + 6; done = p;
        }
        size_t rest = (size_t)(end - done);
        if (rest >= cap / 2) { cap *= 2; char *nb = malloc(cap + 1); memcpy(nb, done, rest); free(buf); buf = nb; }
        else memmove(buf, done, rest);
        len = rest;
    }
    fflush(stdout);
    return 0;
}

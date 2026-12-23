/* Stroke font for chart labels. POORIA Graphics' built-in font draws many
 * characters wrongly (e.g. '2' looks like 'S'), and a mislabelled axis is a
 * data error, so Plot draws these strokes with Canvas.line instead.
 * Grid: x 0..4, y 0..8 (baseline 6). Each word is a polyline of "xy" points. */
#include "pd_vm.h"
#include <math.h>
#include <string.h>

static const char *const GLYPHS[95] = {
    /*   ! " # $ % & ' */
    "", "2024 2526", "1012 3032", "1016 3036 0242 0444", "4110010213334445361605 2026",
    "4006 0010110100 3545463635", "4614010010210403051626 2644", "2022",
    /* ( ) * + , - . / */
    "30212536", "10212516", "1234 3214", "2125 0343", "2517", "0343", "2526", "4006",
    /* 0-9 */
    "103041453616050110 0541", "112026 1636", "01103041420646", "004022324344453616 1605",
    "36300444", "400003334445361605", "3010010516364544331304", "004016",
    "103041423313020110 13040516364544 33", "4233130201103041453616",
    /* : ; < = > ? @ */
    "2223 2526", "2223 2517", "411345", "0242 0444", "014305", "0110304142232425 2526",
    "33132444 4441301001051636",
    /* A-Z */
    "0602204246 0444", "06003041423303 3344453606", "4130100105163645",
    "00204245260600", "40000646 0333", "400006 0333", "413010010516364543 4323",
    "0006 4046 0343", "1030 2026 1636", "2040 3035261605", "0006 4003 1246",
    "000646", "0600234046", "06004640", "103041453616050110", "06003041423303",
    "103041453616050110 2446", "06003041423303 2346", "413010010213334445361605",
    "0040 2026", "000516364540", "002640", "0016233640", "0046 4006", "002340 2326",
    "00400646",
    /* [ \ ] ^ _ ` */
    "30101636", "0046", "10303616", "022042", "0747", "1021",
    /* a-z */
    "12324346 44140516 3645", "0006 0516364543321203", "4332120305163645",
    "4046 4332120305163645", "04444332120305163645", "40302126 0232",
    "4332120314344342 4247381807", "0006 0312324346", "2021 122226 1636",
    "3031 32371807", "0006 3204 1446", "10202536", "0206 0312232426 23324346",
    "0206 0312324346", "123243453616050312", "0208 0312324345361605",
    "4248 4332120305163645", "0206 04223243", "4212031434453606", "20253645 0232",
    "020516364542", "022642", "0216233642", "0246 4206", "022642 2618",
    "02420646",
    /* { | } ~ */
    "30212213242536", "2027", "10212233242516", "03123443"};

/* Returns a flat list x1,y1,x2,y2,... for text whose top-left (align 0),
 * top-centre (1) or top-right (2) is at (x, y). */
PD_NATIVE(n_text_strokes) {
  const char *s = pd_arg_text(vm, a[0]);
  double x = pd_arg_num(vm, a[1]), y = pd_arg_num(vm, a[2]), size = pd_arg_num(vm, a[3]);
  int64_t align = pd_arg_int(vm, a[4]);
  if (vm->has_error) return val_nil();
  double unit = size / 8.0;
  size_t chars = 0;
  for (const unsigned char *p = (const unsigned char *)s; *p; p++)
    chars += (*p & 0xC0) != 0x80; /* one cell per UTF-8 code point */
  if (align == 1) x -= (double)chars * 6 * unit / 2 - unit;
  else if (align == 2) x -= (double)chars * 6 * unit - 2 * unit;
  List *out = pd_list_begin(vm, 0);
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    if ((*p & 0xC0) == 0x80) continue;
    const char *g = (*p >= 32 && *p < 127) ? GLYPHS[*p - 32] : GLYPHS['?' - 32];
    int px = -1, py = 0;
    while (*g) {
      if (*g == ' ' || !g[1]) {
        px = -1;
        g++;
        continue;
      }
      int gx = g[0] - '0', gy = g[1] - '0';
      if (px >= 0) {
        const double v[4] = {x + px * unit, y + py * unit, x + gx * unit, y + gy * unit};
        for (int k = 0; k < 4; k++) list_push_value(vm, out, val_num(v[k]));
      }
      px = gx, py = gy;
      g += 2;
    }
    x += 6 * unit;
  }
  return pd_list_end(vm);
}

const NativeEntry pd_font_natives[] = {{"pd_text_strokes", n_text_strokes, 5}, {NULL, NULL, 0}};

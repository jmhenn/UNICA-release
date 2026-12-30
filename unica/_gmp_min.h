/* The few functions of GMP that the kernels use, for machines where the GMP library is present (python-flint brings
   one) but the header is not.  Prototypes as in gmp.h 6.x for 64-bit limbs without nails.  Used by unica/compiled.py
   only if the normal build fails. */
#ifndef UNICA_GMP_MIN_H
#define UNICA_GMP_MIN_H
#include <stdint.h>
typedef unsigned long mp_limb_t; typedef mp_limb_t *mp_ptr; typedef const mp_limb_t *mp_srcptr; typedef long mp_size_t;
_Static_assert(sizeof(mp_limb_t) == 8, "64-bit limbs are needed");
#define mpn_mul_n __gmpn_mul_n
#define mpn_divrem_1 __gmpn_divrem_1
#define mpn_neg __gmpn_neg
#define mpn_add_n __gmpn_add_n
#define mpn_sub_n __gmpn_sub_n
#define mpn_add_1 __gmpn_add_1
#define mpn_sub_1 __gmpn_sub_1
#define mpn_mul_1 __gmpn_mul_1
void __gmpn_mul_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t __gmpn_divrem_1(mp_ptr, mp_size_t, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t __gmpn_neg(mp_ptr, mp_srcptr, mp_size_t);
mp_limb_t __gmpn_add_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t __gmpn_sub_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
mp_limb_t __gmpn_add_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t __gmpn_sub_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
mp_limb_t __gmpn_mul_1(mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
#endif

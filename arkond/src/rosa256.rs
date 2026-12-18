// Upstream Algorithmic Attribution:
//   Byte-level online suffix-automaton lookup following Bo Peng's (BlinkDL) RWKV-8 ROSA
//   (Rapid Online Suffix Automaton) concept & Ukkonen/Blumer SAM construction.
//   Includes 929 simple 1:1 Unicode case-fold mappings (excludes multi-codepoint folds).
//! Wave 11 — Stand 11.5: Pure Safe Rust `Alphabet-ROSA |V| = 256` Suffix Automaton
//! (`256`-Bit `scope_next_mask` + Exact RFC-3629 UTF-8 FSM + `929`-Pair Bijective Casefold).
//!
//! Strictly `#![forbid(unsafe_code)]` inside this module (`0` external crates, arena-backed SAM).

#![forbid(unsafe_code)]

/// Exact 256-bit continuation mask (`1 << next_canon_byte`) per `(node, scope_id)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Mask256 {
    pub words: [u64; 4],
}

impl Mask256 {
    pub const ZERO: Self = Self { words: [0; 4] };

    #[inline]
    pub const fn set_bit(&mut self, b: u8) {
        let idx = (b >> 6) as usize;
        let bit = b & 63;
        self.words[idx] |= 1u64 << bit;
    }

    #[inline]
    pub const fn has_bit(&self, b: u8) -> bool {
        let idx = (b >> 6) as usize;
        let bit = b & 63;
        (self.words[idx] & (1u64 << bit)) != 0
    }

    #[inline]
    pub fn bitor_assign(&mut self, rhs: Self) {
        self.words[0] |= rhs.words[0];
        self.words[1] |= rhs.words[1];
        self.words[2] |= rhs.words[2];
        self.words[3] |= rhs.words[3];
    }

    #[inline]
    pub const fn bitand(self, rhs: Self) -> Self {
        Self {
            words: [
                self.words[0] & rhs.words[0],
                self.words[1] & rhs.words[1],
                self.words[2] & rhs.words[2],
                self.words[3] & rhs.words[3],
            ],
        }
    }

    #[inline]
    pub const fn is_zero(&self) -> bool {
        (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0
    }

    #[inline]
    pub const fn popcount(&self) -> u32 {
        self.words[0].count_ones()
            + self.words[1].count_ones()
            + self.words[2].count_ones()
            + self.words[3].count_ones()
    }

    #[inline]
    pub const fn first_set_byte(&self) -> Option<u8> {
        let mut w = 0usize;
        while w < 4 {
            if self.words[w] != 0 {
                return Some(((w as u8) << 6) + (self.words[w].trailing_zeros() as u8));
            }
            w += 1;
        }
        None
    }
}

// ============================================================================
// 1. Exact 929-Pair Strictly Byte-Length-Preserving (`k -> k`) UTF-8 Casefold
//    (26 ASCII 1B->1B + 440 2B->2B + 463 3B->3B = 929 pairs across U+0000..U+2FFF;
//     excludes all 15 length-changing characters such as İ, Ⱥ, Ⱦ, ẞ, Ω, K, Å)
// ============================================================================

pub const CASEFOLD_PAIRS_1B_COUNT: usize = 26;
pub const CASEFOLD_PAIRS_2B_COUNT: usize = 440;
pub const CASEFOLD_PAIRS_3B_COUNT: usize = 463;
pub const CASEFOLD_TOTAL_BIJECTIVE_PAIRS: usize =
    CASEFOLD_PAIRS_1B_COUNT + CASEFOLD_PAIRS_2B_COUNT + CASEFOLD_PAIRS_3B_COUNT; // 929

pub const CASEFOLD_2B_440: [(u16, u16); 440] = [
    (0xC380, 0xC3A0), (0xC381, 0xC3A1), (0xC382, 0xC3A2), (0xC383, 0xC3A3), (0xC384, 0xC3A4), (0xC385, 0xC3A5),
    (0xC386, 0xC3A6), (0xC387, 0xC3A7), (0xC388, 0xC3A8), (0xC389, 0xC3A9), (0xC38A, 0xC3AA), (0xC38B, 0xC3AB),
    (0xC38C, 0xC3AC), (0xC38D, 0xC3AD), (0xC38E, 0xC3AE), (0xC38F, 0xC3AF), (0xC390, 0xC3B0), (0xC391, 0xC3B1),
    (0xC392, 0xC3B2), (0xC393, 0xC3B3), (0xC394, 0xC3B4), (0xC395, 0xC3B5), (0xC396, 0xC3B6), (0xC398, 0xC3B8),
    (0xC399, 0xC3B9), (0xC39A, 0xC3BA), (0xC39B, 0xC3BB), (0xC39C, 0xC3BC), (0xC39D, 0xC3BD), (0xC39E, 0xC3BE),
    (0xC480, 0xC481), (0xC482, 0xC483), (0xC484, 0xC485), (0xC486, 0xC487), (0xC488, 0xC489), (0xC48A, 0xC48B),
    (0xC48C, 0xC48D), (0xC48E, 0xC48F), (0xC490, 0xC491), (0xC492, 0xC493), (0xC494, 0xC495), (0xC496, 0xC497),
    (0xC498, 0xC499), (0xC49A, 0xC49B), (0xC49C, 0xC49D), (0xC49E, 0xC49F), (0xC4A0, 0xC4A1), (0xC4A2, 0xC4A3),
    (0xC4A4, 0xC4A5), (0xC4A6, 0xC4A7), (0xC4A8, 0xC4A9), (0xC4AA, 0xC4AB), (0xC4AC, 0xC4AD), (0xC4AE, 0xC4AF),
    (0xC4B2, 0xC4B3), (0xC4B4, 0xC4B5), (0xC4B6, 0xC4B7), (0xC4B9, 0xC4BA), (0xC4BB, 0xC4BC), (0xC4BD, 0xC4BE),
    (0xC4BF, 0xC580), (0xC581, 0xC582), (0xC583, 0xC584), (0xC585, 0xC586), (0xC587, 0xC588), (0xC58A, 0xC58B),
    (0xC58C, 0xC58D), (0xC58E, 0xC58F), (0xC590, 0xC591), (0xC592, 0xC593), (0xC594, 0xC595), (0xC596, 0xC597),
    (0xC598, 0xC599), (0xC59A, 0xC59B), (0xC59C, 0xC59D), (0xC59E, 0xC59F), (0xC5A0, 0xC5A1), (0xC5A2, 0xC5A3),
    (0xC5A4, 0xC5A5), (0xC5A6, 0xC5A7), (0xC5A8, 0xC5A9), (0xC5AA, 0xC5AB), (0xC5AC, 0xC5AD), (0xC5AE, 0xC5AF),
    (0xC5B0, 0xC5B1), (0xC5B2, 0xC5B3), (0xC5B4, 0xC5B5), (0xC5B6, 0xC5B7), (0xC5B8, 0xC3BF), (0xC5B9, 0xC5BA),
    (0xC5BB, 0xC5BC), (0xC5BD, 0xC5BE), (0xC681, 0xC993), (0xC682, 0xC683), (0xC684, 0xC685), (0xC686, 0xC994),
    (0xC687, 0xC688), (0xC689, 0xC996), (0xC68A, 0xC997), (0xC68B, 0xC68C), (0xC68E, 0xC79D), (0xC68F, 0xC999),
    (0xC690, 0xC99B), (0xC691, 0xC692), (0xC693, 0xC9A0), (0xC694, 0xC9A3), (0xC696, 0xC9A9), (0xC697, 0xC9A8),
    (0xC698, 0xC699), (0xC69C, 0xC9AF), (0xC69D, 0xC9B2), (0xC69F, 0xC9B5), (0xC6A0, 0xC6A1), (0xC6A2, 0xC6A3),
    (0xC6A4, 0xC6A5), (0xC6A6, 0xCA80), (0xC6A7, 0xC6A8), (0xC6A9, 0xCA83), (0xC6AC, 0xC6AD), (0xC6AE, 0xCA88),
    (0xC6AF, 0xC6B0), (0xC6B1, 0xCA8A), (0xC6B2, 0xCA8B), (0xC6B3, 0xC6B4), (0xC6B5, 0xC6B6), (0xC6B7, 0xCA92),
    (0xC6B8, 0xC6B9), (0xC6BC, 0xC6BD), (0xC784, 0xC786), (0xC785, 0xC786), (0xC787, 0xC789), (0xC788, 0xC789),
    (0xC78A, 0xC78C), (0xC78B, 0xC78C), (0xC78D, 0xC78E), (0xC78F, 0xC790), (0xC791, 0xC792), (0xC793, 0xC794),
    (0xC795, 0xC796), (0xC797, 0xC798), (0xC799, 0xC79A), (0xC79B, 0xC79C), (0xC79E, 0xC79F), (0xC7A0, 0xC7A1),
    (0xC7A2, 0xC7A3), (0xC7A4, 0xC7A5), (0xC7A6, 0xC7A7), (0xC7A8, 0xC7A9), (0xC7AA, 0xC7AB), (0xC7AC, 0xC7AD),
    (0xC7AE, 0xC7AF), (0xC7B1, 0xC7B3), (0xC7B2, 0xC7B3), (0xC7B4, 0xC7B5), (0xC7B6, 0xC695), (0xC7B7, 0xC6BF),
    (0xC7B8, 0xC7B9), (0xC7BA, 0xC7BB), (0xC7BC, 0xC7BD), (0xC7BE, 0xC7BF), (0xC880, 0xC881), (0xC882, 0xC883),
    (0xC884, 0xC885), (0xC886, 0xC887), (0xC888, 0xC889), (0xC88A, 0xC88B), (0xC88C, 0xC88D), (0xC88E, 0xC88F),
    (0xC890, 0xC891), (0xC892, 0xC893), (0xC894, 0xC895), (0xC896, 0xC897), (0xC898, 0xC899), (0xC89A, 0xC89B),
    (0xC89C, 0xC89D), (0xC89E, 0xC89F), (0xC8A0, 0xC69E), (0xC8A2, 0xC8A3), (0xC8A4, 0xC8A5), (0xC8A6, 0xC8A7),
    (0xC8A8, 0xC8A9), (0xC8AA, 0xC8AB), (0xC8AC, 0xC8AD), (0xC8AE, 0xC8AF), (0xC8B0, 0xC8B1), (0xC8B2, 0xC8B3),
    (0xC8BB, 0xC8BC), (0xC8BD, 0xC69A), (0xC981, 0xC982), (0xC983, 0xC680), (0xC984, 0xCA89), (0xC985, 0xCA8C),
    (0xC986, 0xC987), (0xC988, 0xC989), (0xC98A, 0xC98B), (0xC98C, 0xC98D), (0xC98E, 0xC98F), (0xCDB0, 0xCDB1),
    (0xCDB2, 0xCDB3), (0xCDB6, 0xCDB7), (0xCDBF, 0xCFB3), (0xCE86, 0xCEAC), (0xCE88, 0xCEAD), (0xCE89, 0xCEAE),
    (0xCE8A, 0xCEAF), (0xCE8C, 0xCF8C), (0xCE8E, 0xCF8D), (0xCE8F, 0xCF8E), (0xCE91, 0xCEB1), (0xCE92, 0xCEB2),
    (0xCE93, 0xCEB3), (0xCE94, 0xCEB4), (0xCE95, 0xCEB5), (0xCE96, 0xCEB6), (0xCE97, 0xCEB7), (0xCE98, 0xCEB8),
    (0xCE99, 0xCEB9), (0xCE9A, 0xCEBA), (0xCE9B, 0xCEBB), (0xCE9C, 0xCEBC), (0xCE9D, 0xCEBD), (0xCE9E, 0xCEBE),
    (0xCE9F, 0xCEBF), (0xCEA0, 0xCF80), (0xCEA1, 0xCF81), (0xCEA3, 0xCF83), (0xCEA4, 0xCF84), (0xCEA5, 0xCF85),
    (0xCEA6, 0xCF86), (0xCEA7, 0xCF87), (0xCEA8, 0xCF88), (0xCEA9, 0xCF89), (0xCEAA, 0xCF8A), (0xCEAB, 0xCF8B),
    (0xCF8F, 0xCF97), (0xCF98, 0xCF99), (0xCF9A, 0xCF9B), (0xCF9C, 0xCF9D), (0xCF9E, 0xCF9F), (0xCFA0, 0xCFA1),
    (0xCFA2, 0xCFA3), (0xCFA4, 0xCFA5), (0xCFA6, 0xCFA7), (0xCFA8, 0xCFA9), (0xCFAA, 0xCFAB), (0xCFAC, 0xCFAD),
    (0xCFAE, 0xCFAF), (0xCFB4, 0xCEB8), (0xCFB7, 0xCFB8), (0xCFB9, 0xCFB2), (0xCFBA, 0xCFBB), (0xCFBD, 0xCDBB),
    (0xCFBE, 0xCDBC), (0xCFBF, 0xCDBD), (0xD080, 0xD190), (0xD081, 0xD191), (0xD082, 0xD192), (0xD083, 0xD193),
    (0xD084, 0xD194), (0xD085, 0xD195), (0xD086, 0xD196), (0xD087, 0xD197), (0xD088, 0xD198), (0xD089, 0xD199),
    (0xD08A, 0xD19A), (0xD08B, 0xD19B), (0xD08C, 0xD19C), (0xD08D, 0xD19D), (0xD08E, 0xD19E), (0xD08F, 0xD19F),
    (0xD090, 0xD0B0), (0xD091, 0xD0B1), (0xD092, 0xD0B2), (0xD093, 0xD0B3), (0xD094, 0xD0B4), (0xD095, 0xD0B5),
    (0xD096, 0xD0B6), (0xD097, 0xD0B7), (0xD098, 0xD0B8), (0xD099, 0xD0B9), (0xD09A, 0xD0BA), (0xD09B, 0xD0BB),
    (0xD09C, 0xD0BC), (0xD09D, 0xD0BD), (0xD09E, 0xD0BE), (0xD09F, 0xD0BF), (0xD0A0, 0xD180), (0xD0A1, 0xD181),
    (0xD0A2, 0xD182), (0xD0A3, 0xD183), (0xD0A4, 0xD184), (0xD0A5, 0xD185), (0xD0A6, 0xD186), (0xD0A7, 0xD187),
    (0xD0A8, 0xD188), (0xD0A9, 0xD189), (0xD0AA, 0xD18A), (0xD0AB, 0xD18B), (0xD0AC, 0xD18C), (0xD0AD, 0xD18D),
    (0xD0AE, 0xD18E), (0xD0AF, 0xD18F), (0xD1A0, 0xD1A1), (0xD1A2, 0xD1A3), (0xD1A4, 0xD1A5), (0xD1A6, 0xD1A7),
    (0xD1A8, 0xD1A9), (0xD1AA, 0xD1AB), (0xD1AC, 0xD1AD), (0xD1AE, 0xD1AF), (0xD1B0, 0xD1B1), (0xD1B2, 0xD1B3),
    (0xD1B4, 0xD1B5), (0xD1B6, 0xD1B7), (0xD1B8, 0xD1B9), (0xD1BA, 0xD1BB), (0xD1BC, 0xD1BD), (0xD1BE, 0xD1BF),
    (0xD280, 0xD281), (0xD28A, 0xD28B), (0xD28C, 0xD28D), (0xD28E, 0xD28F), (0xD290, 0xD291), (0xD292, 0xD293),
    (0xD294, 0xD295), (0xD296, 0xD297), (0xD298, 0xD299), (0xD29A, 0xD29B), (0xD29C, 0xD29D), (0xD29E, 0xD29F),
    (0xD2A0, 0xD2A1), (0xD2A2, 0xD2A3), (0xD2A4, 0xD2A5), (0xD2A6, 0xD2A7), (0xD2A8, 0xD2A9), (0xD2AA, 0xD2AB),
    (0xD2AC, 0xD2AD), (0xD2AE, 0xD2AF), (0xD2B0, 0xD2B1), (0xD2B2, 0xD2B3), (0xD2B4, 0xD2B5), (0xD2B6, 0xD2B7),
    (0xD2B8, 0xD2B9), (0xD2BA, 0xD2BB), (0xD2BC, 0xD2BD), (0xD2BE, 0xD2BF), (0xD380, 0xD38F), (0xD381, 0xD382),
    (0xD383, 0xD384), (0xD385, 0xD386), (0xD387, 0xD388), (0xD389, 0xD38A), (0xD38B, 0xD38C), (0xD38D, 0xD38E),
    (0xD390, 0xD391), (0xD392, 0xD393), (0xD394, 0xD395), (0xD396, 0xD397), (0xD398, 0xD399), (0xD39A, 0xD39B),
    (0xD39C, 0xD39D), (0xD39E, 0xD39F), (0xD3A0, 0xD3A1), (0xD3A2, 0xD3A3), (0xD3A4, 0xD3A5), (0xD3A6, 0xD3A7),
    (0xD3A8, 0xD3A9), (0xD3AA, 0xD3AB), (0xD3AC, 0xD3AD), (0xD3AE, 0xD3AF), (0xD3B0, 0xD3B1), (0xD3B2, 0xD3B3),
    (0xD3B4, 0xD3B5), (0xD3B6, 0xD3B7), (0xD3B8, 0xD3B9), (0xD3BA, 0xD3BB), (0xD3BC, 0xD3BD), (0xD3BE, 0xD3BF),
    (0xD480, 0xD481), (0xD482, 0xD483), (0xD484, 0xD485), (0xD486, 0xD487), (0xD488, 0xD489), (0xD48A, 0xD48B),
    (0xD48C, 0xD48D), (0xD48E, 0xD48F), (0xD490, 0xD491), (0xD492, 0xD493), (0xD494, 0xD495), (0xD496, 0xD497),
    (0xD498, 0xD499), (0xD49A, 0xD49B), (0xD49C, 0xD49D), (0xD49E, 0xD49F), (0xD4A0, 0xD4A1), (0xD4A2, 0xD4A3),
    (0xD4A4, 0xD4A5), (0xD4A6, 0xD4A7), (0xD4A8, 0xD4A9), (0xD4AA, 0xD4AB), (0xD4AC, 0xD4AD), (0xD4AE, 0xD4AF),
    (0xD4B1, 0xD5A1), (0xD4B2, 0xD5A2), (0xD4B3, 0xD5A3), (0xD4B4, 0xD5A4), (0xD4B5, 0xD5A5), (0xD4B6, 0xD5A6),
    (0xD4B7, 0xD5A7), (0xD4B8, 0xD5A8), (0xD4B9, 0xD5A9), (0xD4BA, 0xD5AA), (0xD4BB, 0xD5AB), (0xD4BC, 0xD5AC),
    (0xD4BD, 0xD5AD), (0xD4BE, 0xD5AE), (0xD4BF, 0xD5AF), (0xD580, 0xD5B0), (0xD581, 0xD5B1), (0xD582, 0xD5B2),
    (0xD583, 0xD5B3), (0xD584, 0xD5B4), (0xD585, 0xD5B5), (0xD586, 0xD5B6), (0xD587, 0xD5B7), (0xD588, 0xD5B8),
    (0xD589, 0xD5B9), (0xD58A, 0xD5BA), (0xD58B, 0xD5BB), (0xD58C, 0xD5BC), (0xD58D, 0xD5BD), (0xD58E, 0xD5BE),
    (0xD58F, 0xD5BF), (0xD590, 0xD680), (0xD591, 0xD681), (0xD592, 0xD682), (0xD593, 0xD683), (0xD594, 0xD684),
    (0xD595, 0xD685), (0xD596, 0xD686),
];

pub const CASEFOLD_3B_463: [(u32, u32); 463] = [
    (0xE182A0, 0xE2B480), (0xE182A1, 0xE2B481), (0xE182A2, 0xE2B482), (0xE182A3, 0xE2B483), (0xE182A4, 0xE2B484),
    (0xE182A5, 0xE2B485), (0xE182A6, 0xE2B486), (0xE182A7, 0xE2B487), (0xE182A8, 0xE2B488), (0xE182A9, 0xE2B489),
    (0xE182AA, 0xE2B48A), (0xE182AB, 0xE2B48B), (0xE182AC, 0xE2B48C), (0xE182AD, 0xE2B48D), (0xE182AE, 0xE2B48E),
    (0xE182AF, 0xE2B48F), (0xE182B0, 0xE2B490), (0xE182B1, 0xE2B491), (0xE182B2, 0xE2B492), (0xE182B3, 0xE2B493),
    (0xE182B4, 0xE2B494), (0xE182B5, 0xE2B495), (0xE182B6, 0xE2B496), (0xE182B7, 0xE2B497), (0xE182B8, 0xE2B498),
    (0xE182B9, 0xE2B499), (0xE182BA, 0xE2B49A), (0xE182BB, 0xE2B49B), (0xE182BC, 0xE2B49C), (0xE182BD, 0xE2B49D),
    (0xE182BE, 0xE2B49E), (0xE182BF, 0xE2B49F), (0xE18380, 0xE2B4A0), (0xE18381, 0xE2B4A1), (0xE18382, 0xE2B4A2),
    (0xE18383, 0xE2B4A3), (0xE18384, 0xE2B4A4), (0xE18385, 0xE2B4A5), (0xE18387, 0xE2B4A7), (0xE1838D, 0xE2B4AD),
    (0xE18FB0, 0xE18FB8), (0xE18FB1, 0xE18FB9), (0xE18FB2, 0xE18FBA), (0xE18FB3, 0xE18FBB), (0xE18FB4, 0xE18FBC),
    (0xE18FB5, 0xE18FBD), (0xE1B290, 0xE18390), (0xE1B291, 0xE18391), (0xE1B292, 0xE18392), (0xE1B293, 0xE18393),
    (0xE1B294, 0xE18394), (0xE1B295, 0xE18395), (0xE1B296, 0xE18396), (0xE1B297, 0xE18397), (0xE1B298, 0xE18398),
    (0xE1B299, 0xE18399), (0xE1B29A, 0xE1839A), (0xE1B29B, 0xE1839B), (0xE1B29C, 0xE1839C), (0xE1B29D, 0xE1839D),
    (0xE1B29E, 0xE1839E), (0xE1B29F, 0xE1839F), (0xE1B2A0, 0xE183A0), (0xE1B2A1, 0xE183A1), (0xE1B2A2, 0xE183A2),
    (0xE1B2A3, 0xE183A3), (0xE1B2A4, 0xE183A4), (0xE1B2A5, 0xE183A5), (0xE1B2A6, 0xE183A6), (0xE1B2A7, 0xE183A7),
    (0xE1B2A8, 0xE183A8), (0xE1B2A9, 0xE183A9), (0xE1B2AA, 0xE183AA), (0xE1B2AB, 0xE183AB), (0xE1B2AC, 0xE183AC),
    (0xE1B2AD, 0xE183AD), (0xE1B2AE, 0xE183AE), (0xE1B2AF, 0xE183AF), (0xE1B2B0, 0xE183B0), (0xE1B2B1, 0xE183B1),
    (0xE1B2B2, 0xE183B2), (0xE1B2B3, 0xE183B3), (0xE1B2B4, 0xE183B4), (0xE1B2B5, 0xE183B5), (0xE1B2B6, 0xE183B6),
    (0xE1B2B7, 0xE183B7), (0xE1B2B8, 0xE183B8), (0xE1B2B9, 0xE183B9), (0xE1B2BA, 0xE183BA), (0xE1B2BD, 0xE183BD),
    (0xE1B2BE, 0xE183BE), (0xE1B2BF, 0xE183BF), (0xE1B880, 0xE1B881), (0xE1B882, 0xE1B883), (0xE1B884, 0xE1B885),
    (0xE1B886, 0xE1B887), (0xE1B888, 0xE1B889), (0xE1B88A, 0xE1B88B), (0xE1B88C, 0xE1B88D), (0xE1B88E, 0xE1B88F),
    (0xE1B890, 0xE1B891), (0xE1B892, 0xE1B893), (0xE1B894, 0xE1B895), (0xE1B896, 0xE1B897), (0xE1B898, 0xE1B899),
    (0xE1B89A, 0xE1B89B), (0xE1B89C, 0xE1B89D), (0xE1B89E, 0xE1B89F), (0xE1B8A0, 0xE1B8A1), (0xE1B8A2, 0xE1B8A3),
    (0xE1B8A4, 0xE1B8A5), (0xE1B8A6, 0xE1B8A7), (0xE1B8A8, 0xE1B8A9), (0xE1B8AA, 0xE1B8AB), (0xE1B8AC, 0xE1B8AD),
    (0xE1B8AE, 0xE1B8AF), (0xE1B8B0, 0xE1B8B1), (0xE1B8B2, 0xE1B8B3), (0xE1B8B4, 0xE1B8B5), (0xE1B8B6, 0xE1B8B7),
    (0xE1B8B8, 0xE1B8B9), (0xE1B8BA, 0xE1B8BB), (0xE1B8BC, 0xE1B8BD), (0xE1B8BE, 0xE1B8BF), (0xE1B980, 0xE1B981),
    (0xE1B982, 0xE1B983), (0xE1B984, 0xE1B985), (0xE1B986, 0xE1B987), (0xE1B988, 0xE1B989), (0xE1B98A, 0xE1B98B),
    (0xE1B98C, 0xE1B98D), (0xE1B98E, 0xE1B98F), (0xE1B990, 0xE1B991), (0xE1B992, 0xE1B993), (0xE1B994, 0xE1B995),
    (0xE1B996, 0xE1B997), (0xE1B998, 0xE1B999), (0xE1B99A, 0xE1B99B), (0xE1B99C, 0xE1B99D), (0xE1B99E, 0xE1B99F),
    (0xE1B9A0, 0xE1B9A1), (0xE1B9A2, 0xE1B9A3), (0xE1B9A4, 0xE1B9A5), (0xE1B9A6, 0xE1B9A7), (0xE1B9A8, 0xE1B9A9),
    (0xE1B9AA, 0xE1B9AB), (0xE1B9AC, 0xE1B9AD), (0xE1B9AE, 0xE1B9AF), (0xE1B9B0, 0xE1B9B1), (0xE1B9B2, 0xE1B9B3),
    (0xE1B9B4, 0xE1B9B5), (0xE1B9B6, 0xE1B9B7), (0xE1B9B8, 0xE1B9B9), (0xE1B9BA, 0xE1B9BB), (0xE1B9BC, 0xE1B9BD),
    (0xE1B9BE, 0xE1B9BF), (0xE1BA80, 0xE1BA81), (0xE1BA82, 0xE1BA83), (0xE1BA84, 0xE1BA85), (0xE1BA86, 0xE1BA87),
    (0xE1BA88, 0xE1BA89), (0xE1BA8A, 0xE1BA8B), (0xE1BA8C, 0xE1BA8D), (0xE1BA8E, 0xE1BA8F), (0xE1BA90, 0xE1BA91),
    (0xE1BA92, 0xE1BA93), (0xE1BA94, 0xE1BA95), (0xE1BAA0, 0xE1BAA1), (0xE1BAA2, 0xE1BAA3), (0xE1BAA4, 0xE1BAA5),
    (0xE1BAA6, 0xE1BAA7), (0xE1BAA8, 0xE1BAA9), (0xE1BAAA, 0xE1BAAB), (0xE1BAAC, 0xE1BAAD), (0xE1BAAE, 0xE1BAAF),
    (0xE1BAB0, 0xE1BAB1), (0xE1BAB2, 0xE1BAB3), (0xE1BAB4, 0xE1BAB5), (0xE1BAB6, 0xE1BAB7), (0xE1BAB8, 0xE1BAB9),
    (0xE1BABA, 0xE1BABB), (0xE1BABC, 0xE1BABD), (0xE1BABE, 0xE1BABF), (0xE1BB80, 0xE1BB81), (0xE1BB82, 0xE1BB83),
    (0xE1BB84, 0xE1BB85), (0xE1BB86, 0xE1BB87), (0xE1BB88, 0xE1BB89), (0xE1BB8A, 0xE1BB8B), (0xE1BB8C, 0xE1BB8D),
    (0xE1BB8E, 0xE1BB8F), (0xE1BB90, 0xE1BB91), (0xE1BB92, 0xE1BB93), (0xE1BB94, 0xE1BB95), (0xE1BB96, 0xE1BB97),
    (0xE1BB98, 0xE1BB99), (0xE1BB9A, 0xE1BB9B), (0xE1BB9C, 0xE1BB9D), (0xE1BB9E, 0xE1BB9F), (0xE1BBA0, 0xE1BBA1),
    (0xE1BBA2, 0xE1BBA3), (0xE1BBA4, 0xE1BBA5), (0xE1BBA6, 0xE1BBA7), (0xE1BBA8, 0xE1BBA9), (0xE1BBAA, 0xE1BBAB),
    (0xE1BBAC, 0xE1BBAD), (0xE1BBAE, 0xE1BBAF), (0xE1BBB0, 0xE1BBB1), (0xE1BBB2, 0xE1BBB3), (0xE1BBB4, 0xE1BBB5),
    (0xE1BBB6, 0xE1BBB7), (0xE1BBB8, 0xE1BBB9), (0xE1BBBA, 0xE1BBBB), (0xE1BBBC, 0xE1BBBD), (0xE1BBBE, 0xE1BBBF),
    (0xE1BC88, 0xE1BC80), (0xE1BC89, 0xE1BC81), (0xE1BC8A, 0xE1BC82), (0xE1BC8B, 0xE1BC83), (0xE1BC8C, 0xE1BC84),
    (0xE1BC8D, 0xE1BC85), (0xE1BC8E, 0xE1BC86), (0xE1BC8F, 0xE1BC87), (0xE1BC98, 0xE1BC90), (0xE1BC99, 0xE1BC91),
    (0xE1BC9A, 0xE1BC92), (0xE1BC9B, 0xE1BC93), (0xE1BC9C, 0xE1BC94), (0xE1BC9D, 0xE1BC95), (0xE1BCA8, 0xE1BCA0),
    (0xE1BCA9, 0xE1BCA1), (0xE1BCAA, 0xE1BCA2), (0xE1BCAB, 0xE1BCA3), (0xE1BCAC, 0xE1BCA4), (0xE1BCAD, 0xE1BCA5),
    (0xE1BCAE, 0xE1BCA6), (0xE1BCAF, 0xE1BCA7), (0xE1BCB8, 0xE1BCB0), (0xE1BCB9, 0xE1BCB1), (0xE1BCBA, 0xE1BCB2),
    (0xE1BCBB, 0xE1BCB3), (0xE1BCBC, 0xE1BCB4), (0xE1BCBD, 0xE1BCB5), (0xE1BCBE, 0xE1BCB6), (0xE1BCBF, 0xE1BCB7),
    (0xE1BD88, 0xE1BD80), (0xE1BD89, 0xE1BD81), (0xE1BD8A, 0xE1BD82), (0xE1BD8B, 0xE1BD83), (0xE1BD8C, 0xE1BD84),
    (0xE1BD8D, 0xE1BD85), (0xE1BD99, 0xE1BD91), (0xE1BD9B, 0xE1BD93), (0xE1BD9D, 0xE1BD95), (0xE1BD9F, 0xE1BD97),
    (0xE1BDA8, 0xE1BDA0), (0xE1BDA9, 0xE1BDA1), (0xE1BDAA, 0xE1BDA2), (0xE1BDAB, 0xE1BDA3), (0xE1BDAC, 0xE1BDA4),
    (0xE1BDAD, 0xE1BDA5), (0xE1BDAE, 0xE1BDA6), (0xE1BDAF, 0xE1BDA7), (0xE1BE88, 0xE1BE80), (0xE1BE89, 0xE1BE81),
    (0xE1BE8A, 0xE1BE82), (0xE1BE8B, 0xE1BE83), (0xE1BE8C, 0xE1BE84), (0xE1BE8D, 0xE1BE85), (0xE1BE8E, 0xE1BE86),
    (0xE1BE8F, 0xE1BE87), (0xE1BE98, 0xE1BE90), (0xE1BE99, 0xE1BE91), (0xE1BE9A, 0xE1BE92), (0xE1BE9B, 0xE1BE93),
    (0xE1BE9C, 0xE1BE94), (0xE1BE9D, 0xE1BE95), (0xE1BE9E, 0xE1BE96), (0xE1BE9F, 0xE1BE97), (0xE1BEA8, 0xE1BEA0),
    (0xE1BEA9, 0xE1BEA1), (0xE1BEAA, 0xE1BEA2), (0xE1BEAB, 0xE1BEA3), (0xE1BEAC, 0xE1BEA4), (0xE1BEAD, 0xE1BEA5),
    (0xE1BEAE, 0xE1BEA6), (0xE1BEAF, 0xE1BEA7), (0xE1BEB8, 0xE1BEB0), (0xE1BEB9, 0xE1BEB1), (0xE1BEBA, 0xE1BDB0),
    (0xE1BEBB, 0xE1BDB1), (0xE1BEBC, 0xE1BEB3), (0xE1BF88, 0xE1BDB2), (0xE1BF89, 0xE1BDB3), (0xE1BF8A, 0xE1BDB4),
    (0xE1BF8B, 0xE1BDB5), (0xE1BF8C, 0xE1BF83), (0xE1BF98, 0xE1BF90), (0xE1BF99, 0xE1BF91), (0xE1BF9A, 0xE1BDB6),
    (0xE1BF9B, 0xE1BDB7), (0xE1BFA8, 0xE1BFA0), (0xE1BFA9, 0xE1BFA1), (0xE1BFAA, 0xE1BDBA), (0xE1BFAB, 0xE1BDBB),
    (0xE1BFAC, 0xE1BFA5), (0xE1BFB8, 0xE1BDB8), (0xE1BFB9, 0xE1BDB9), (0xE1BFBA, 0xE1BDBC), (0xE1BFBB, 0xE1BDBD),
    (0xE1BFBC, 0xE1BFB3), (0xE284B2, 0xE2858E), (0xE285A0, 0xE285B0), (0xE285A1, 0xE285B1), (0xE285A2, 0xE285B2),
    (0xE285A3, 0xE285B3), (0xE285A4, 0xE285B4), (0xE285A5, 0xE285B5), (0xE285A6, 0xE285B6), (0xE285A7, 0xE285B7),
    (0xE285A8, 0xE285B8), (0xE285A9, 0xE285B9), (0xE285AA, 0xE285BA), (0xE285AB, 0xE285BB), (0xE285AC, 0xE285BC),
    (0xE285AD, 0xE285BD), (0xE285AE, 0xE285BE), (0xE285AF, 0xE285BF), (0xE28683, 0xE28684), (0xE292B6, 0xE29390),
    (0xE292B7, 0xE29391), (0xE292B8, 0xE29392), (0xE292B9, 0xE29393), (0xE292BA, 0xE29394), (0xE292BB, 0xE29395),
    (0xE292BC, 0xE29396), (0xE292BD, 0xE29397), (0xE292BE, 0xE29398), (0xE292BF, 0xE29399), (0xE29380, 0xE2939A),
    (0xE29381, 0xE2939B), (0xE29382, 0xE2939C), (0xE29383, 0xE2939D), (0xE29384, 0xE2939E), (0xE29385, 0xE2939F),
    (0xE29386, 0xE293A0), (0xE29387, 0xE293A1), (0xE29388, 0xE293A2), (0xE29389, 0xE293A3), (0xE2938A, 0xE293A4),
    (0xE2938B, 0xE293A5), (0xE2938C, 0xE293A6), (0xE2938D, 0xE293A7), (0xE2938E, 0xE293A8), (0xE2938F, 0xE293A9),
    (0xE2B080, 0xE2B0B0), (0xE2B081, 0xE2B0B1), (0xE2B082, 0xE2B0B2), (0xE2B083, 0xE2B0B3), (0xE2B084, 0xE2B0B4),
    (0xE2B085, 0xE2B0B5), (0xE2B086, 0xE2B0B6), (0xE2B087, 0xE2B0B7), (0xE2B088, 0xE2B0B8), (0xE2B089, 0xE2B0B9),
    (0xE2B08A, 0xE2B0BA), (0xE2B08B, 0xE2B0BB), (0xE2B08C, 0xE2B0BC), (0xE2B08D, 0xE2B0BD), (0xE2B08E, 0xE2B0BE),
    (0xE2B08F, 0xE2B0BF), (0xE2B090, 0xE2B180), (0xE2B091, 0xE2B181), (0xE2B092, 0xE2B182), (0xE2B093, 0xE2B183),
    (0xE2B094, 0xE2B184), (0xE2B095, 0xE2B185), (0xE2B096, 0xE2B186), (0xE2B097, 0xE2B187), (0xE2B098, 0xE2B188),
    (0xE2B099, 0xE2B189), (0xE2B09A, 0xE2B18A), (0xE2B09B, 0xE2B18B), (0xE2B09C, 0xE2B18C), (0xE2B09D, 0xE2B18D),
    (0xE2B09E, 0xE2B18E), (0xE2B09F, 0xE2B18F), (0xE2B0A0, 0xE2B190), (0xE2B0A1, 0xE2B191), (0xE2B0A2, 0xE2B192),
    (0xE2B0A3, 0xE2B193), (0xE2B0A4, 0xE2B194), (0xE2B0A5, 0xE2B195), (0xE2B0A6, 0xE2B196), (0xE2B0A7, 0xE2B197),
    (0xE2B0A8, 0xE2B198), (0xE2B0A9, 0xE2B199), (0xE2B0AA, 0xE2B19A), (0xE2B0AB, 0xE2B19B), (0xE2B0AC, 0xE2B19C),
    (0xE2B0AD, 0xE2B19D), (0xE2B0AE, 0xE2B19E), (0xE2B0AF, 0xE2B19F), (0xE2B1A0, 0xE2B1A1), (0xE2B1A3, 0xE1B5BD),
    (0xE2B1A7, 0xE2B1A8), (0xE2B1A9, 0xE2B1AA), (0xE2B1AB, 0xE2B1AC), (0xE2B1B2, 0xE2B1B3), (0xE2B1B5, 0xE2B1B6),
    (0xE2B280, 0xE2B281), (0xE2B282, 0xE2B283), (0xE2B284, 0xE2B285), (0xE2B286, 0xE2B287), (0xE2B288, 0xE2B289),
    (0xE2B28A, 0xE2B28B), (0xE2B28C, 0xE2B28D), (0xE2B28E, 0xE2B28F), (0xE2B290, 0xE2B291), (0xE2B292, 0xE2B293),
    (0xE2B294, 0xE2B295), (0xE2B296, 0xE2B297), (0xE2B298, 0xE2B299), (0xE2B29A, 0xE2B29B), (0xE2B29C, 0xE2B29D),
    (0xE2B29E, 0xE2B29F), (0xE2B2A0, 0xE2B2A1), (0xE2B2A2, 0xE2B2A3), (0xE2B2A4, 0xE2B2A5), (0xE2B2A6, 0xE2B2A7),
    (0xE2B2A8, 0xE2B2A9), (0xE2B2AA, 0xE2B2AB), (0xE2B2AC, 0xE2B2AD), (0xE2B2AE, 0xE2B2AF), (0xE2B2B0, 0xE2B2B1),
    (0xE2B2B2, 0xE2B2B3), (0xE2B2B4, 0xE2B2B5), (0xE2B2B6, 0xE2B2B7), (0xE2B2B8, 0xE2B2B9), (0xE2B2BA, 0xE2B2BB),
    (0xE2B2BC, 0xE2B2BD), (0xE2B2BE, 0xE2B2BF), (0xE2B380, 0xE2B381), (0xE2B382, 0xE2B383), (0xE2B384, 0xE2B385),
    (0xE2B386, 0xE2B387), (0xE2B388, 0xE2B389), (0xE2B38A, 0xE2B38B), (0xE2B38C, 0xE2B38D), (0xE2B38E, 0xE2B38F),
    (0xE2B390, 0xE2B391), (0xE2B392, 0xE2B393), (0xE2B394, 0xE2B395), (0xE2B396, 0xE2B397), (0xE2B398, 0xE2B399),
    (0xE2B39A, 0xE2B39B), (0xE2B39C, 0xE2B39D), (0xE2B39E, 0xE2B39F), (0xE2B3A0, 0xE2B3A1), (0xE2B3A2, 0xE2B3A3),
    (0xE2B3AB, 0xE2B3AC), (0xE2B3AD, 0xE2B3AE), (0xE2B3B2, 0xE2B3B3),
];

pub const LOWER_2B_BITS: [u64; 32] = [
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0xFF7FFFFF00000000,
    0x54A8AAAAAAAAAAAA, 0x54AAAAAAAAAAA955, 0xA251212A46241129, 0xAA28AAAAB5555240,
    0x100AAAA8AAAAAAAA, 0x002483090AD8AA84, 0x0000000000041F09, 0x0000000000000000,
    0x0000000000000000, 0x388A000000000000, 0xFFFEF00000000000, 0x090CAAAAAA807FFB,
    0xFFFF000000000000, 0xAAAAAAAAFFFFFFFF, 0xAAAAAAAAAAAAA802, 0xAAAAAAAAAAAAD554,
    0x0000AAAAAAAAAAAA, 0xFFFFFFFE00000000, 0x000000000000007F, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
    0x0000000000000000, 0x0000000000000000, 0x0000000000000000, 0x0000000000000000,
];

pub const LOWER_3B_SORTED: [u32; 463] = [
    0xE18390, 0xE18391, 0xE18392, 0xE18393, 0xE18394, 0xE18395, 0xE18396, 0xE18397,
    0xE18398, 0xE18399, 0xE1839A, 0xE1839B, 0xE1839C, 0xE1839D, 0xE1839E, 0xE1839F,
    0xE183A0, 0xE183A1, 0xE183A2, 0xE183A3, 0xE183A4, 0xE183A5, 0xE183A6, 0xE183A7,
    0xE183A8, 0xE183A9, 0xE183AA, 0xE183AB, 0xE183AC, 0xE183AD, 0xE183AE, 0xE183AF,
    0xE183B0, 0xE183B1, 0xE183B2, 0xE183B3, 0xE183B4, 0xE183B5, 0xE183B6, 0xE183B7,
    0xE183B8, 0xE183B9, 0xE183BA, 0xE183BD, 0xE183BE, 0xE183BF, 0xE18FB8, 0xE18FB9,
    0xE18FBA, 0xE18FBB, 0xE18FBC, 0xE18FBD, 0xE1B5BD, 0xE1B881, 0xE1B883, 0xE1B885,
    0xE1B887, 0xE1B889, 0xE1B88B, 0xE1B88D, 0xE1B88F, 0xE1B891, 0xE1B893, 0xE1B895,
    0xE1B897, 0xE1B899, 0xE1B89B, 0xE1B89D, 0xE1B89F, 0xE1B8A1, 0xE1B8A3, 0xE1B8A5,
    0xE1B8A7, 0xE1B8A9, 0xE1B8AB, 0xE1B8AD, 0xE1B8AF, 0xE1B8B1, 0xE1B8B3, 0xE1B8B5,
    0xE1B8B7, 0xE1B8B9, 0xE1B8BB, 0xE1B8BD, 0xE1B8BF, 0xE1B981, 0xE1B983, 0xE1B985,
    0xE1B987, 0xE1B989, 0xE1B98B, 0xE1B98D, 0xE1B98F, 0xE1B991, 0xE1B993, 0xE1B995,
    0xE1B997, 0xE1B999, 0xE1B99B, 0xE1B99D, 0xE1B99F, 0xE1B9A1, 0xE1B9A3, 0xE1B9A5,
    0xE1B9A7, 0xE1B9A9, 0xE1B9AB, 0xE1B9AD, 0xE1B9AF, 0xE1B9B1, 0xE1B9B3, 0xE1B9B5,
    0xE1B9B7, 0xE1B9B9, 0xE1B9BB, 0xE1B9BD, 0xE1B9BF, 0xE1BA81, 0xE1BA83, 0xE1BA85,
    0xE1BA87, 0xE1BA89, 0xE1BA8B, 0xE1BA8D, 0xE1BA8F, 0xE1BA91, 0xE1BA93, 0xE1BA95,
    0xE1BAA1, 0xE1BAA3, 0xE1BAA5, 0xE1BAA7, 0xE1BAA9, 0xE1BAAB, 0xE1BAAD, 0xE1BAAF,
    0xE1BAB1, 0xE1BAB3, 0xE1BAB5, 0xE1BAB7, 0xE1BAB9, 0xE1BABB, 0xE1BABD, 0xE1BABF,
    0xE1BB81, 0xE1BB83, 0xE1BB85, 0xE1BB87, 0xE1BB89, 0xE1BB8B, 0xE1BB8D, 0xE1BB8F,
    0xE1BB91, 0xE1BB93, 0xE1BB95, 0xE1BB97, 0xE1BB99, 0xE1BB9B, 0xE1BB9D, 0xE1BB9F,
    0xE1BBA1, 0xE1BBA3, 0xE1BBA5, 0xE1BBA7, 0xE1BBA9, 0xE1BBAB, 0xE1BBAD, 0xE1BBAF,
    0xE1BBB1, 0xE1BBB3, 0xE1BBB5, 0xE1BBB7, 0xE1BBB9, 0xE1BBBB, 0xE1BBBD, 0xE1BBBF,
    0xE1BC80, 0xE1BC81, 0xE1BC82, 0xE1BC83, 0xE1BC84, 0xE1BC85, 0xE1BC86, 0xE1BC87,
    0xE1BC90, 0xE1BC91, 0xE1BC92, 0xE1BC93, 0xE1BC94, 0xE1BC95, 0xE1BCA0, 0xE1BCA1,
    0xE1BCA2, 0xE1BCA3, 0xE1BCA4, 0xE1BCA5, 0xE1BCA6, 0xE1BCA7, 0xE1BCB0, 0xE1BCB1,
    0xE1BCB2, 0xE1BCB3, 0xE1BCB4, 0xE1BCB5, 0xE1BCB6, 0xE1BCB7, 0xE1BD80, 0xE1BD81,
    0xE1BD82, 0xE1BD83, 0xE1BD84, 0xE1BD85, 0xE1BD91, 0xE1BD93, 0xE1BD95, 0xE1BD97,
    0xE1BDA0, 0xE1BDA1, 0xE1BDA2, 0xE1BDA3, 0xE1BDA4, 0xE1BDA5, 0xE1BDA6, 0xE1BDA7,
    0xE1BDB0, 0xE1BDB1, 0xE1BDB2, 0xE1BDB3, 0xE1BDB4, 0xE1BDB5, 0xE1BDB6, 0xE1BDB7,
    0xE1BDB8, 0xE1BDB9, 0xE1BDBA, 0xE1BDBB, 0xE1BDBC, 0xE1BDBD, 0xE1BE80, 0xE1BE81,
    0xE1BE82, 0xE1BE83, 0xE1BE84, 0xE1BE85, 0xE1BE86, 0xE1BE87, 0xE1BE90, 0xE1BE91,
    0xE1BE92, 0xE1BE93, 0xE1BE94, 0xE1BE95, 0xE1BE96, 0xE1BE97, 0xE1BEA0, 0xE1BEA1,
    0xE1BEA2, 0xE1BEA3, 0xE1BEA4, 0xE1BEA5, 0xE1BEA6, 0xE1BEA7, 0xE1BEB0, 0xE1BEB1,
    0xE1BEB3, 0xE1BF83, 0xE1BF90, 0xE1BF91, 0xE1BFA0, 0xE1BFA1, 0xE1BFA5, 0xE1BFB3,
    0xE2858E, 0xE285B0, 0xE285B1, 0xE285B2, 0xE285B3, 0xE285B4, 0xE285B5, 0xE285B6,
    0xE285B7, 0xE285B8, 0xE285B9, 0xE285BA, 0xE285BB, 0xE285BC, 0xE285BD, 0xE285BE,
    0xE285BF, 0xE28684, 0xE29390, 0xE29391, 0xE29392, 0xE29393, 0xE29394, 0xE29395,
    0xE29396, 0xE29397, 0xE29398, 0xE29399, 0xE2939A, 0xE2939B, 0xE2939C, 0xE2939D,
    0xE2939E, 0xE2939F, 0xE293A0, 0xE293A1, 0xE293A2, 0xE293A3, 0xE293A4, 0xE293A5,
    0xE293A6, 0xE293A7, 0xE293A8, 0xE293A9, 0xE2B0B0, 0xE2B0B1, 0xE2B0B2, 0xE2B0B3,
    0xE2B0B4, 0xE2B0B5, 0xE2B0B6, 0xE2B0B7, 0xE2B0B8, 0xE2B0B9, 0xE2B0BA, 0xE2B0BB,
    0xE2B0BC, 0xE2B0BD, 0xE2B0BE, 0xE2B0BF, 0xE2B180, 0xE2B181, 0xE2B182, 0xE2B183,
    0xE2B184, 0xE2B185, 0xE2B186, 0xE2B187, 0xE2B188, 0xE2B189, 0xE2B18A, 0xE2B18B,
    0xE2B18C, 0xE2B18D, 0xE2B18E, 0xE2B18F, 0xE2B190, 0xE2B191, 0xE2B192, 0xE2B193,
    0xE2B194, 0xE2B195, 0xE2B196, 0xE2B197, 0xE2B198, 0xE2B199, 0xE2B19A, 0xE2B19B,
    0xE2B19C, 0xE2B19D, 0xE2B19E, 0xE2B19F, 0xE2B1A1, 0xE2B1A8, 0xE2B1AA, 0xE2B1AC,
    0xE2B1B3, 0xE2B1B6, 0xE2B281, 0xE2B283, 0xE2B285, 0xE2B287, 0xE2B289, 0xE2B28B,
    0xE2B28D, 0xE2B28F, 0xE2B291, 0xE2B293, 0xE2B295, 0xE2B297, 0xE2B299, 0xE2B29B,
    0xE2B29D, 0xE2B29F, 0xE2B2A1, 0xE2B2A3, 0xE2B2A5, 0xE2B2A7, 0xE2B2A9, 0xE2B2AB,
    0xE2B2AD, 0xE2B2AF, 0xE2B2B1, 0xE2B2B3, 0xE2B2B5, 0xE2B2B7, 0xE2B2B9, 0xE2B2BB,
    0xE2B2BD, 0xE2B2BF, 0xE2B381, 0xE2B383, 0xE2B385, 0xE2B387, 0xE2B389, 0xE2B38B,
    0xE2B38D, 0xE2B38F, 0xE2B391, 0xE2B393, 0xE2B395, 0xE2B397, 0xE2B399, 0xE2B39B,
    0xE2B39D, 0xE2B39F, 0xE2B3A1, 0xE2B3A3, 0xE2B3AC, 0xE2B3AE, 0xE2B3B3, 0xE2B480,
    0xE2B481, 0xE2B482, 0xE2B483, 0xE2B484, 0xE2B485, 0xE2B486, 0xE2B487, 0xE2B488,
    0xE2B489, 0xE2B48A, 0xE2B48B, 0xE2B48C, 0xE2B48D, 0xE2B48E, 0xE2B48F, 0xE2B490,
    0xE2B491, 0xE2B492, 0xE2B493, 0xE2B494, 0xE2B495, 0xE2B496, 0xE2B497, 0xE2B498,
    0xE2B499, 0xE2B49A, 0xE2B49B, 0xE2B49C, 0xE2B49D, 0xE2B49E, 0xE2B49F, 0xE2B4A0,
    0xE2B4A1, 0xE2B4A2, 0xE2B4A3, 0xE2B4A4, 0xE2B4A5, 0xE2B4A7, 0xE2B4AD,
];

const fn build_lut2_flat() -> [u16; 2048] {
    let mut tbl = [0u16; 2048];
    let mut i = 0usize;
    while i < CASEFOLD_2B_440.len() {
        let (up, lo) = CASEFOLD_2B_440[i];
        let b0 = ((up >> 8) & 0xFF) as usize;
        let b1 = (up & 0xFF) as usize;
        let idx = ((b0 - 0xC0) << 6) | (b1 - 0x80);
        tbl[idx] = lo;
        i += 1;
    }
    tbl
}

static LUT2_FLAT: [u16; 2048] = build_lut2_flat();

#[inline]
fn lookup_casefold_3b(packed24: u32) -> Option<u32> {
    let mut lo = 0usize;
    let mut hi = CASEFOLD_3B_463.len();
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        let (k, v) = CASEFOLD_3B_463[mid];
        if k == packed24 {
            return Some(v);
        } else if k < packed24 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    None
}

/// Strictly byte-length-preserving (`out.len() == buf.len()`, `0` byte drift) 929-pair UTF-8 casefold.
pub fn casefold_bijective_in_place(buf: &mut [u8]) {
    let n = buf.len();
    let mut i = 0usize;
    while i < n {
        let b0 = buf[i];
        if b0 >= 0x41 && b0 <= 0x5A {
            buf[i] = b0 + 0x20;
            i += 1;
        } else if b0 >= 0xC2 && b0 <= 0xDF && i + 1 < n && (buf[i + 1] & 0xC0) == 0x80 {
            let idx = (((b0 - 0xC0) as usize) << 6) | ((buf[i + 1] - 0x80) as usize);
            let mapped = LUT2_FLAT[idx];
            if mapped != 0 {
                buf[i] = (mapped >> 8) as u8;
                buf[i + 1] = (mapped & 0xFF) as u8;
            }
            i += 2;
        } else if b0 >= 0xE0
            && b0 <= 0xE2
            && i + 2 < n
            && (buf[i + 1] & 0xC0) == 0x80
            && (buf[i + 2] & 0xC0) == 0x80
        {
            let p24 = ((b0 as u32) << 16) | ((buf[i + 1] as u32) << 8) | (buf[i + 2] as u32);
            if let Some(lo24) = lookup_casefold_3b(p24) {
                buf[i] = ((lo24 >> 16) & 0xFF) as u8;
                buf[i + 1] = ((lo24 >> 8) & 0xFF) as u8;
                buf[i + 2] = (lo24 & 0xFF) as u8;
            }
            i += 3;
        } else {
            i += 1;
        }
    }
}

#[inline]
pub fn casefold_bijective_vec(raw: &[u8]) -> Vec<u8> {
    let mut out = raw.to_vec();
    casefold_bijective_in_place(&mut out);
    out
}

pub fn has_bijective_lowercase_letter(raw: &[u8]) -> bool {
    let n = raw.len();
    for &b in raw {
        if b >= 0x61 && b <= 0x7A {
            return true;
        }
    }
    if n >= 2 {
        for i in 0..(n - 1) {
            let b0 = raw[i];
            let b1 = raw[i + 1];
            if b0 >= 0xC2 && b0 <= 0xDF && (b1 & 0xC0) == 0x80 {
                let w = (b0 - 0xC0) as usize;
                let bit = b1 - 0x80;
                if (LOWER_2B_BITS[w] & (1u64 << bit)) != 0 {
                    return true;
                }
            }
        }
    }
    if n >= 3 {
        for i in 0..(n - 2) {
            let b0 = raw[i];
            let b1 = raw[i + 1];
            let b2 = raw[i + 2];
            if b0 >= 0xE0 && b0 <= 0xE2 && (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
                let p24 = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);
                if LOWER_3B_SORTED.binary_search(&p24).is_ok() {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn is_ident_byte(b: u8) -> bool {
    (b >= b'0' && b <= b'9')
        || (b >= b'A' && b <= b'Z')
        || (b >= b'a' && b <= b'z')
        || b == b'_'
        || b >= 0x80
}

pub fn harmonize_multilingual_pred_case(ctx: &[u8], pred: &mut [u8]) {
    if ctx.is_empty() || pred.is_empty() {
        return;
    }
    let mut i = ctx.len();
    while i > 0 && is_ident_byte(ctx[i - 1]) {
        i -= 1;
    }
    let word_b = &ctx[i..];
    if !word_b.is_empty() {
        let folded = casefold_bijective_vec(word_b);
        if folded.as_slice() == word_b && has_bijective_lowercase_letter(word_b) {
            casefold_bijective_in_place(pred);
        }
        return;
    }
    if i >= 3 && matches!(ctx[i - 1], b'.' | b'"' | b'=' | b'(') {
        let mut k = i - 1;
        while k > 0 && matches!(ctx[k - 1], b'"' | b'=' | b' ' | b'(') {
            k -= 1;
        }
        let mut j = k;
        while j > 0 && is_ident_byte(ctx[j - 1]) {
            j -= 1;
        }
        let prev_w = &ctx[j..k];
        if prev_w.starts_with(b"m_")
            || prev_w.starts_with(b"\xd0\xbc_")
            || prev_w == b"rec"
            || prev_w == b"\xd0\xb4\xd0\xbe\xd0\xba"
        {
            casefold_bijective_in_place(pred);
        }
    }
}

// ============================================================================
// 2. Exact RFC-3629 UTF-8 Finite-State Validator & Multi-Byte Tail Backtracker
// ============================================================================

#[inline]
pub const fn utf8_expected_continuation_bytes(lead: u8) -> i32 {
    if lead <= 0x7F {
        0
    } else if lead >= 0xC2 && lead <= 0xDF {
        1
    } else if lead >= 0xE0 && lead <= 0xEF {
        2
    } else if lead >= 0xF0 && lead <= 0xF4 {
        3
    } else {
        -1
    }
}

pub fn utf8_valid_byte_mask_256(need_cont: usize, active_lead: u8, is_first_cont: bool) -> Mask256 {
    let mut mask = Mask256::ZERO;
    if need_cont == 0 {
        for b in 0x00u8..=0x7Fu8 {
            mask.set_bit(b);
        }
        for b in 0xC2u8..=0xF4u8 {
            mask.set_bit(b);
        }
        return mask;
    }
    if is_first_cont {
        let (lo, hi) = match active_lead {
            0xE0 => (0xA0u8, 0xBFu8),
            0xED => (0x80u8, 0x9Fu8), // exclude UTF-16 surrogates U+D800..U+DFFF
            0xF0 => (0x90u8, 0xBFu8),
            0xF4 => (0x80u8, 0x8Fu8), // <= U+10FFFF
            _ => (0x80u8, 0xBFu8),
        };
        for b in lo..=hi {
            mask.set_bit(b);
        }
        return mask;
    }
    for b in 0x80u8..=0xBFu8 {
        mask.set_bit(b);
    }
    mask
}

/// Validates strict RFC-3629 UTF-8 via the byte-level FSM.
pub fn is_valid_utf8_rfc3629(raw: &[u8]) -> bool {
    let mut need = 0usize;
    let mut lead = 0u8;
    let mut first_cont = false;
    for &b in raw {
        if need == 0 {
            let exp = utf8_expected_continuation_bytes(b);
            if exp < 0 {
                return false;
            }
            need = exp as usize;
            lead = b;
            first_cont = need > 0;
        } else {
            let valid = if first_cont {
                match lead {
                    0xE0 => b >= 0xA0 && b <= 0xBF,
                    0xED => b >= 0x80 && b <= 0x9F,
                    0xF0 => b >= 0x90 && b <= 0xBF,
                    0xF4 => b >= 0x80 && b <= 0x8F,
                    _ => (b & 0xC0) == 0x80,
                }
            } else {
                (b & 0xC0) == 0x80
            };
            if !valid {
                return false;
            }
            need -= 1;
            first_cont = false;
        }
    }
    need == 0
}

/// Returns `(remaining_continuations_needed, active_lead_byte, is_first_continuation)` for a prefix.
pub fn utf8_tail_state(prefix: &[u8]) -> (usize, u8, bool) {
    let n = prefix.len();
    if n == 0 {
        return (0, 0, false);
    }
    let mut cont_seen = 0usize;
    let mut idx = n;
    while idx > 0 && cont_seen < 3 && (prefix[idx - 1] & 0xC0) == 0x80 {
        cont_seen += 1;
        idx -= 1;
    }
    if idx == 0 {
        return (0, 0, false);
    }
    let lead = prefix[idx - 1];
    let exp = utf8_expected_continuation_bytes(lead);
    if exp <= 0 || cont_seen >= (exp as usize) {
        return (0, 0, false);
    }
    ((exp as usize) - cont_seen, lead, cont_seen == 0)
}

/// Strips any incomplete multi-byte UTF-8 codepoint tail at the end of a lookahead burst.
pub fn trim_incomplete_utf8_tail(raw: &[u8]) -> &[u8] {
    let (need, lead, _) = utf8_tail_state(raw);
    if need == 0 {
        return raw;
    }
    let exp = utf8_expected_continuation_bytes(lead);
    if exp <= 0 {
        return raw;
    }
    let consumed = (exp as usize) + 1 - need;
    if consumed <= raw.len() {
        &raw[..raw.len() - consumed]
    } else {
        &[]
    }
}

// ============================================================================
// 3. Pure-Byte CRC32 + 6-Byte Shingle Multilingual Scope CountSketch (ABTT)
// ============================================================================

const fn build_crc32_table() -> [u32; 256] {
    let mut tbl = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320u32 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        tbl[i as usize] = c;
        i += 1;
    }
    tbl
}

static CRC32_TABLE: [u32; 256] = build_crc32_table();

#[inline]
pub fn crc32_ieee(data: &[u8], init: u32) -> u32 {
    let mut crc = !init;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

const SKETCH_DIM: usize = 256;

#[inline]
const fn isqrt_u128_rosa(n: u128) -> u64 {
    if n < 2 {
        return n as u64;
    }
    let shift = (128 - n.leading_zeros() + 1) & !1;
    let mut x: u128 = 1u128 << (shift / 2);
    loop {
        let nx = (x + n / x) >> 1;
        if nx >= x {
            return x as u64;
        }
        x = nx;
    }
}

fn compute_scope_sketch(canon: &[u8]) -> [i32; SKETCH_DIM] {
    let mut raw = [0i64; SKETCH_DIM];
    let mut out = [0i32; SKETCH_DIM];
    let m = canon.len();
    if m < 3 {
        return out;
    }
    let is_w = |b: u8| (b >= b'0' && b <= b'9') || (b >= b'a' && b <= b'z') || b >= 0x80;
    let mut add_crc = |span: &[u8], w_q10: i64, sh: u32| {
        let h = crc32_ieee(span, 0);
        let idx = (h as usize) % SKETCH_DIM;
        raw[idx] += if ((h >> sh) & 1) == 0 { w_q10 } else { -w_q10 };
    };

    let mut i = 0usize;
    while i < m {
        if is_w(canon[i]) {
            let s = i;
            while i < m && is_w(canon[i]) {
                i += 1;
            }
            let lw = i - s;
            if lw >= 4 {
                let wb = &canon[s..i];
                add_crc(wb, 1792, 17); // 1.75 * 1024
                if lw >= 8 {
                    add_crc(&wb[..8], 1126, 19); // 1.10 * 1024
                }
            }
        } else {
            i += 1;
        }
    }

    if m >= 6 {
        for p in 0..=(m - 6) {
            if is_w(canon[p]) && is_w(canon[p + 2]) && is_w(canon[p + 5]) {
                let h6 = (canon[p] as u64).wrapping_mul(2_166_136_261)
                    .wrapping_add((canon[p + 1] as u64).wrapping_mul(16_777_619))
                    .wrapping_add((canon[p + 2] as u64).wrapping_mul(374_761_393))
                    .wrapping_add((canon[p + 3] as u64).wrapping_mul(668_265_263))
                    .wrapping_add((canon[p + 4] as u64).wrapping_mul(2_246_822_519))
                    .wrapping_add((canon[p + 5] as u64).wrapping_mul(3_266_489_917));
                let idx = (h6 % (SKETCH_DIM as u64)) as usize;
                raw[idx] += if ((h6 >> 21) & 1) == 0 { 461 } else { -461 }; // 0.45 * 1024
            }
        }
    }

    let mut sq: u128 = 0;
    for &v in &raw {
        let a = v.unsigned_abs() as u128;
        sq = sq.saturating_add(a * a);
    }
    if sq > 0 {
        let norm = isqrt_u128_rosa(sq).max(1) as i128;
        for d in 0..SKETCH_DIM {
            let scaled = ((raw[d] as i128) * 65536i128) / norm;
            out[d] = scaled.clamp(-2_147_483_647, 2_147_483_647) as i32;
        }
    }
    out
}

// ============================================================================
// 4. Arena-Backed Zero-Allocation `AlphabetRosa256` Suffix Automaton (`|V|=256`)
// ============================================================================

const NO_IDX: u32 = u32::MAX;
const INLINE_EDGES_CAP: usize = 4;
const INLINE_POSTS_CAP: usize = 2;
const MAX_SCOPES_PER_NODE: usize = 24;

#[derive(Clone, Copy, Debug)]
struct ScopePosting {
    scope_id: u16,
    last_pos: u32,
    next_mask: Mask256,
}

impl Default for ScopePosting {
    fn default() -> Self {
        Self {
            scope_id: u16::MAX,
            last_pos: 0,
            next_mask: Mask256::ZERO,
        }
    }
}

#[derive(Clone, Copy)]
struct SamNode {
    length: u32,
    link: i32,
    inline_deg: u8,
    inline_post_len: u8,
    dense_edge_idx: u32,
    overflow_post_idx: u32,
    inline_edges: [(u8, u32); INLINE_EDGES_CAP],
    inline_posts: [ScopePosting; INLINE_POSTS_CAP],
}

impl SamNode {
    const fn new(length: u32, link: i32) -> Self {
        Self {
            length,
            link,
            inline_deg: 0,
            inline_post_len: 0,
            dense_edge_idx: NO_IDX,
            overflow_post_idx: NO_IDX,
            inline_edges: [(0, NO_IDX); INLINE_EDGES_CAP],
            inline_posts: [
                ScopePosting {
                    scope_id: u16::MAX,
                    last_pos: 0,
                    next_mask: Mask256::ZERO,
                };
                INLINE_POSTS_CAP
            ],
        }
    }
}

#[derive(Clone, Debug)]
pub struct RosaDraftResult {
    pub predicted_bytes: Vec<u8>,
    pub matched_byte_len: usize,
    pub winning_scope_id: i32,
    pub candidate_scopes_count: usize,
    pub intra_scope_branch_count: u32,
    pub end_branch_mask: Mask256,
    pub valid_utf8: bool,
}

pub struct AlphabetRosa256 {
    nodes: Vec<SamNode>,
    dense_edges: Vec<[u32; 256]>,
    overflow_posts: Vec<Vec<ScopePosting>>,
    orig_tape: Vec<u8>,
    canon_tape: Vec<u8>,
    scope_names: Vec<String>,
    scope_end_pos: Vec<u32>,
    scope_sketches: Vec<[i32; SKETCH_DIM]>,
    last_node: u32,
    last_scope: u16,
    pub min_match_bytes: u32,
}

impl AlphabetRosa256 {
    pub fn with_capacity(est_bytes: usize) -> Self {
        let mut nodes = Vec::with_capacity(est_bytes.saturating_mul(2).max(64));
        nodes.push(SamNode::new(0, -1));
        Self {
            nodes,
            dense_edges: Vec::with_capacity(64),
            overflow_posts: Vec::new(),
            orig_tape: Vec::with_capacity(est_bytes),
            canon_tape: Vec::with_capacity(est_bytes),
            scope_names: Vec::new(),
            scope_end_pos: Vec::new(),
            scope_sketches: Vec::new(),
            last_node: 0,
            last_scope: u16::MAX,
            min_match_bytes: 3,
        }
    }

    #[inline]
    pub fn num_bytes(&self) -> usize {
        self.orig_tape.len()
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn num_scopes(&self) -> usize {
        self.scope_names.len()
    }

    #[inline]
    fn get_edge(&self, node_idx: u32, b: u8) -> u32 {
        let nd = &self.nodes[node_idx as usize];
        if nd.dense_edge_idx != NO_IDX {
            return self.dense_edges[nd.dense_edge_idx as usize][b as usize];
        }
        let deg = nd.inline_deg as usize;
        for i in 0..deg {
            if nd.inline_edges[i].0 == b {
                return nd.inline_edges[i].1;
            }
        }
        NO_IDX
    }

    #[inline]
    fn set_edge(&mut self, node_idx: u32, b: u8, target: u32) {
        let d_idx = self.nodes[node_idx as usize].dense_edge_idx;
        if d_idx != NO_IDX {
            self.dense_edges[d_idx as usize][b as usize] = target;
            return;
        }
        let deg = self.nodes[node_idx as usize].inline_deg as usize;
        for i in 0..deg {
            if self.nodes[node_idx as usize].inline_edges[i].0 == b {
                self.nodes[node_idx as usize].inline_edges[i].1 = target;
                return;
            }
        }
        if deg < INLINE_EDGES_CAP {
            self.nodes[node_idx as usize].inline_edges[deg] = (b, target);
            self.nodes[node_idx as usize].inline_deg = (deg + 1) as u8;
            return;
        }
        let mut row = [NO_IDX; 256];
        for i in 0..INLINE_EDGES_CAP {
            let (eb, et) = self.nodes[node_idx as usize].inline_edges[i];
            row[eb as usize] = et;
        }
        row[b as usize] = target;
        let new_d = self.dense_edges.len() as u32;
        self.dense_edges.push(row);
        self.nodes[node_idx as usize].dense_edge_idx = new_d;
        self.nodes[node_idx as usize].inline_deg = 0;
    }

    fn record_scope_cont(&mut self, node_idx: u32, scope_id: u16, prev_pos: u32, next_canon_b: u8) {
        let nd = &mut self.nodes[node_idx as usize];
        if nd.overflow_post_idx == NO_IDX {
            let plen = nd.inline_post_len as usize;
            for i in 0..plen {
                if nd.inline_posts[i].scope_id == scope_id {
                    nd.inline_posts[i].last_pos = prev_pos;
                    nd.inline_posts[i].next_mask.set_bit(next_canon_b);
                    return;
                }
            }
            if plen < INLINE_POSTS_CAP {
                let mut m = Mask256::ZERO;
                m.set_bit(next_canon_b);
                nd.inline_posts[plen] = ScopePosting {
                    scope_id,
                    last_pos: prev_pos,
                    next_mask: m,
                };
                nd.inline_post_len = (plen + 1) as u8;
                return;
            }
            let mut vec = Vec::with_capacity(4);
            for i in 0..INLINE_POSTS_CAP {
                vec.push(nd.inline_posts[i]);
            }
            let mut m = Mask256::ZERO;
            m.set_bit(next_canon_b);
            vec.push(ScopePosting {
                scope_id,
                last_pos: prev_pos,
                next_mask: m,
            });
            let ov_idx = self.overflow_posts.len() as u32;
            self.overflow_posts.push(vec);
            nd.overflow_post_idx = ov_idx;
            nd.inline_post_len = 0;
        } else {
            let list = &mut self.overflow_posts[nd.overflow_post_idx as usize];
            for item in list.iter_mut() {
                if item.scope_id == scope_id {
                    item.last_pos = prev_pos;
                    item.next_mask.set_bit(next_canon_b);
                    return;
                }
            }
            let mut m = Mask256::ZERO;
            m.set_bit(next_canon_b);
            if list.len() < MAX_SCOPES_PER_NODE {
                list.push(ScopePosting {
                    scope_id,
                    last_pos: prev_pos,
                    next_mask: m,
                });
            } else if let Some((min_i, _)) = list.iter().enumerate().min_by_key(|(_, p)| p.last_pos) {
                list[min_i] = ScopePosting {
                    scope_id,
                    last_pos: prev_pos,
                    next_mask: m,
                };
            }
        }
    }

    fn extend_byte(&mut self, orig_b: u8, canon_b: u8, scope_id: u16, is_sentinel: bool) {
        let pos = self.orig_tape.len() as u32;
        if !is_sentinel && pos > 0 && self.last_node > 0 && self.last_scope == scope_id {
            let prev_pos = pos - 1;
            let mut u = self.last_node;
            while u > 0 && self.nodes[u as usize].length >= self.min_match_bytes {
                self.record_scope_cont(u, scope_id, prev_pos, canon_b);
                let lnk = self.nodes[u as usize].link;
                if lnk <= 0 {
                    break;
                }
                u = lnk as u32;
            }
        }

        self.orig_tape.push(orig_b);
        self.canon_tape.push(canon_b);
        if is_sentinel {
            self.last_node = 0;
            self.last_scope = u16::MAX;
            return;
        }

        let cur = self.nodes.len() as u32;
        let cur_len = self.nodes[self.last_node as usize].length + 1;
        self.nodes.push(SamNode::new(cur_len, 0));

        let mut p = self.last_node as i32;
        while p != -1 && self.get_edge(p as u32, canon_b) == NO_IDX {
            self.set_edge(p as u32, canon_b, cur);
            p = self.nodes[p as usize].link;
        }

        if p == -1 {
            self.nodes[cur as usize].link = 0;
        } else {
            let pu = p as u32;
            let q = self.get_edge(pu, canon_b);
            if self.nodes[pu as usize].length + 1 == self.nodes[q as usize].length {
                self.nodes[cur as usize].link = q as i32;
            } else {
                let clone_idx = self.nodes.len() as u32;
                let mut cloned = self.nodes[q as usize];
                cloned.length = self.nodes[pu as usize].length + 1;
                if cloned.dense_edge_idx != NO_IDX {
                    let copied_row = self.dense_edges[cloned.dense_edge_idx as usize];
                    cloned.dense_edge_idx = self.dense_edges.len() as u32;
                    self.dense_edges.push(copied_row);
                }
                if cloned.overflow_post_idx != NO_IDX {
                    let copied_posts = self.overflow_posts[cloned.overflow_post_idx as usize].clone();
                    cloned.overflow_post_idx = self.overflow_posts.len() as u32;
                    self.overflow_posts.push(copied_posts);
                }
                self.nodes.push(cloned);

                while p != -1 && self.get_edge(p as u32, canon_b) == q {
                    self.set_edge(p as u32, canon_b, clone_idx);
                    p = self.nodes[p as usize].link;
                }
                self.nodes[q as usize].link = clone_idx as i32;
                self.nodes[cur as usize].link = clone_idx as i32;
            }
        }
        self.last_node = cur;
        self.last_scope = scope_id;
    }

    /// Ingests a module's UTF-8 bytes into the `|V| = 256` Byte-SAM with `929`-pair bijective casefold.
    pub fn ingest_scope(&mut self, module_name: &str, raw_bytes: &[u8]) -> u16 {
        if self.scope_names.len() >= (u16::MAX as usize) - 1 {
            return u16::MAX - 2;
        }
        let scope_id = self.scope_names.len() as u16;
        let canon = casefold_bijective_vec(raw_bytes);
        debug_assert_eq!(canon.len(), raw_bytes.len());

        let mut hdr_and_body = Vec::with_capacity(module_name.len() + 1 + canon.len());
        hdr_and_body.extend_from_slice(module_name.as_bytes());
        hdr_and_body.push(b' ');
        casefold_bijective_in_place(&mut hdr_and_body);
        hdr_and_body.extend_from_slice(&canon);
        let sk = compute_scope_sketch(&hdr_and_body);

        self.scope_names.push(module_name.to_string());
        self.scope_sketches.push(sk);

        self.last_node = 0;
        self.last_scope = u16::MAX;
        for (&ob, &cb) in raw_bytes.iter().zip(canon.iter()) {
            self.extend_byte(ob, cb, scope_id, false);
        }
        let end_p = self.orig_tape.len() as u32;
        self.scope_end_pos.push(end_p);
        self.extend_byte(0, 0, scope_id, true);
        scope_id
    }

    fn walk_canon(&self, seq: &[u8]) -> (u32, u32) {
        let mut v = 0u32;
        let mut l_cur = 0u32;
        for &cb in seq {
            while v > 0 && self.get_edge(v, cb) == NO_IDX {
                let lnk = self.nodes[v as usize].link;
                v = if lnk >= 0 { lnk as u32 } else { 0 };
                l_cur = self.nodes[v as usize].length;
            }
            let nxt = self.get_edge(v, cb);
            if nxt != NO_IDX {
                v = nxt;
                l_cur += 1;
            } else {
                v = 0;
                l_cur = 0;
            }
        }
        (v, l_cur)
    }

    fn lookup_posting(&self, node_idx: u32, scope_id: u16) -> Option<ScopePosting> {
        let nd = &self.nodes[node_idx as usize];
        if nd.overflow_post_idx == NO_IDX {
            for i in 0..(nd.inline_post_len as usize) {
                if nd.inline_posts[i].scope_id == scope_id {
                    return Some(nd.inline_posts[i]);
                }
            }
            None
        } else {
            self.overflow_posts[nd.overflow_post_idx as usize]
                .iter()
                .copied()
                .find(|p| p.scope_id == scope_id)
        }
    }

    /// Drafts up to `max_draft_bytes` (`K = 16` default) deterministic RFC-3629 UTF-8 bytes in `< 50 us`.
    pub fn draft_burst(
        &self,
        context_bytes: &[u8],
        max_draft_bytes: usize,
        scope_hint: Option<u16>,
    ) -> RosaDraftResult {
        if context_bytes.is_empty() || self.nodes.len() <= 1 || max_draft_bytes == 0 {
            return RosaDraftResult {
                predicted_bytes: Vec::new(),
                matched_byte_len: 0,
                winning_scope_id: -1,
                candidate_scopes_count: 0,
                intra_scope_branch_count: 0,
                end_branch_mask: Mask256::ZERO,
                valid_utf8: true,
            };
        }

        let win_start = context_bytes.len().saturating_sub(160);
        let tail = &context_bytes[win_start..];
        if tail.last() == Some(&b';') {
            return RosaDraftResult {
                predicted_bytes: Vec::new(),
                matched_byte_len: 0,
                winning_scope_id: -1,
                candidate_scopes_count: 0,
                intra_scope_branch_count: 0,
                end_branch_mask: Mask256::ZERO,
                valid_utf8: true,
            };
        }

        let mut canon_buf = [0u8; 160];
        let tlen = tail.len();
        canon_buf[..tlen].copy_from_slice(tail);
        casefold_bijective_in_place(&mut canon_buf[..tlen]);

        let (v, l_cur) = self.walk_canon(&canon_buf[..tlen]);
        if v == 0 || l_cur < self.min_match_bytes {
            return RosaDraftResult {
                predicted_bytes: Vec::new(),
                matched_byte_len: l_cur as usize,
                winning_scope_id: -1,
                candidate_scopes_count: 0,
                intra_scope_branch_count: 0,
                end_branch_mask: Mask256::ZERO,
                valid_utf8: true,
            };
        }

        let mut cand_posts: [ScopePosting; MAX_SCOPES_PER_NODE] = [ScopePosting::default(); MAX_SCOPES_PER_NODE];
        let mut n_cands = 0usize;
        let mut u = v;
        let mut eff_len = l_cur.min(self.nodes[u as usize].length);

        while u > 0 && self.nodes[u as usize].length >= self.min_match_bytes {
            let nd = &self.nodes[u as usize];
            if nd.overflow_post_idx == NO_IDX {
                for i in 0..(nd.inline_post_len as usize) {
                    let pst = nd.inline_posts[i];
                    let sc = pst.scope_id as usize;
                    if sc < self.scope_end_pos.len()
                        && pst.last_pos + 1 < self.scope_end_pos[sc]
                        && !pst.next_mask.is_zero()
                        && n_cands < MAX_SCOPES_PER_NODE
                    {
                        cand_posts[n_cands] = pst;
                        n_cands += 1;
                    }
                }
            } else {
                for &pst in &self.overflow_posts[nd.overflow_post_idx as usize] {
                    let sc = pst.scope_id as usize;
                    if sc < self.scope_end_pos.len()
                        && pst.last_pos + 1 < self.scope_end_pos[sc]
                        && !pst.next_mask.is_zero()
                        && n_cands < MAX_SCOPES_PER_NODE
                    {
                        cand_posts[n_cands] = pst;
                        n_cands += 1;
                    }
                }
            }
            if n_cands > 0 {
                eff_len = l_cur.min(nd.length);
                break;
            }
            let lnk = nd.link;
            u = if lnk > 0 { lnk as u32 } else { 0 };
        }

        if n_cands == 0 {
            return RosaDraftResult {
                predicted_bytes: Vec::new(),
                matched_byte_len: l_cur as usize,
                winning_scope_id: -1,
                candidate_scopes_count: 0,
                intra_scope_branch_count: 0,
                end_branch_mask: Mask256::ZERO,
                valid_utf8: true,
            };
        }

        let winner_post = if let Some(hint_sc) = scope_hint {
            cand_posts[..n_cands]
                .iter()
                .copied()
                .find(|p| p.scope_id == hint_sc)
                .unwrap_or(cand_posts[0])
        } else if n_cands == 1 {
            cand_posts[0]
        } else {
            let anc_end = context_bytes.len().min(640);
            let mut q_canon = casefold_bijective_vec(&context_bytes[..anc_end]);
            if context_bytes.len() > anc_end {
                q_canon.push(b' ');
                q_canon.extend_from_slice(&canon_buf[..tlen]);
            }
            let q_sk = compute_scope_sketch(&q_canon);
            let mut best_p = cand_posts[0];
            let mut best_score = i64::MIN;
            for &pst in &cand_posts[..n_cands] {
                let sc_sk = &self.scope_sketches[pst.scope_id as usize];
                let mut dot = 0i64;
                for d in 0..SKETCH_DIM {
                    dot += (q_sk[d] as i64) * (sc_sk[d] as i64);
                }
                if dot > best_score {
                    best_score = dot;
                    best_p = pst;
                }
            }
            best_p
        };

        let init_branches = winner_post.next_mask.popcount();
        if init_branches != 1 {
            return RosaDraftResult {
                predicted_bytes: Vec::new(),
                matched_byte_len: eff_len as usize,
                winning_scope_id: winner_post.scope_id as i32,
                candidate_scopes_count: n_cands,
                intra_scope_branch_count: init_branches,
                end_branch_mask: winner_post.next_mask,
                valid_utf8: true,
            };
        }

        let sc_lim = self.scope_end_pos[winner_post.scope_id as usize] as usize;
        let mut pos = (winner_post.last_pos as usize) + 1;
        let mut cur_u = u;
        let mut cur_len = eff_len;
        let mut raw_draft = Vec::with_capacity(max_draft_bytes);
        let mut stop_mask = Mask256::ZERO;

        while raw_draft.len() < max_draft_bytes && pos < sc_lim {
            let ob = self.orig_tape[pos];
            let cb = self.canon_tape[pos];
            if ob == 0 {
                break;
            }
            raw_draft.push(ob);
            pos += 1;

            // Advance SAM cursor along canon_tape[pos - 1] and check next intra-scope branch mask
            while cur_u > 0 && self.get_edge(cur_u, cb) == NO_IDX {
                let lnk = self.nodes[cur_u as usize].link;
                cur_u = if lnk >= 0 { lnk as u32 } else { 0 };
                cur_len = self.nodes[cur_u as usize].length;
            }
            let nxt = self.get_edge(cur_u, cb);
            if nxt == NO_IDX {
                break;
            }
            cur_u = nxt;
            cur_len += 1;
            if cur_len >= self.min_match_bytes {
                if let Some(npst) = self.lookup_posting(cur_u, winner_post.scope_id) {
                    if npst.next_mask.popcount() > 1 {
                        stop_mask = npst.next_mask;
                        break;
                    }
                }
            }
        }

        let (ctx_need, _, _) = utf8_tail_state(context_bytes);
        if ctx_need == 0 {
            let trimmed_len = trim_incomplete_utf8_tail(&raw_draft).len();
            raw_draft.truncate(trimmed_len);
        }
        harmonize_multilingual_pred_case(context_bytes, &mut raw_draft);
        let ok_utf8 = if ctx_need == 0 {
            is_valid_utf8_rfc3629(&raw_draft)
        } else {
            let mut joined = Vec::with_capacity(4 + raw_draft.len());
            let tail_cp = context_bytes.len().saturating_sub(4);
            joined.extend_from_slice(&context_bytes[tail_cp..]);
            joined.extend_from_slice(&raw_draft);
            is_valid_utf8_rfc3629(trim_incomplete_utf8_tail(&joined))
        };

        RosaDraftResult {
            predicted_bytes: raw_draft,
            matched_byte_len: eff_len as usize,
            winning_scope_id: winner_post.scope_id as i32,
            candidate_scopes_count: n_cands,
            intra_scope_branch_count: 1,
            end_branch_mask: stop_mask,
            valid_utf8: ok_utf8,
        }
    }
}

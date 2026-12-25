# Most of the code here has been modified from:
# https://huggingface.co/spaces/huggingface/text-data-filtering
# --------------------------------------------------------

import string

import emoji

# special characters
MAIN_SPECIAL_CHARACTERS = string.punctuation + string.digits + string.whitespace
# Only symbols and punctuation belong here: words are stripped of these
# characters and they count towards the special-character ratio, so a letter
# or vowel sign of any script must not be listed.
OTHER_SPECIAL_CHARACTERS = (
    "\u00a0"  # no-break space, escaped so that it is not saved as a plain space
    "    　    ￼’“”–▬…✦�­£​•€«»°·═"
    "×＾˘⇓↓↑←→（）§″′´¿−±∈﻿¢‚„½¼¾¹²³―⁃，ˌ¸‹›ʺˈʻ¦‐⠀‰‑≤≥‖"
    "◆●■►▼▲▴∆▻¡★☆✱ːº。¯˜¥≈†：∼⁄・♡✓⊕․．⋅÷１‟；،、¨◦˚"
    "゜ʼ≖ʼ¤℃√！【】‿∞➤～۩☛₨➩☻๑٪♥《‘©﴿٬？▷♫∟™ª₪®「—❖"
    "」﴾》"
    # Arabic semicolon, question mark and full stop; Devanagari danda and double danda
    "\u061b\u061f\u06d4\u0964\u0965"
)
EMOJI = list(emoji.EMOJI_DATA.keys())
SPECIAL_CHARACTERS = set(MAIN_SPECIAL_CHARACTERS + OTHER_SPECIAL_CHARACTERS)
SPECIAL_CHARACTERS.update(EMOJI)
SENTENCEPIECE_STRIP_CHARS = SPECIAL_CHARACTERS | {"\u2581"}

# various whitespaces for whitespace normalization
# whitespaces in unicode can be found here:
# https://en.wikipedia.org/wiki/Whitespace_character
VARIOUS_WHITESPACES = {
    " ",
    "	",
    " ",
    " ",
    " ",
    " ",
    " ",
    " ",
    " ",
    " ",
    " ",
    " ",
    " ",
    " ",
    " ",
    " ",
    "　",
    "​",
    "‌",
    "‍",
    "⁠",
    "￼",
    "",
}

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
    "    　    ￼’“”–▬…✦�­£​•€«»°·═"
    "×＾˘⇓↓↑←→（）§″′´¿−±∈﻿¢‚„½¼¾¹²³―⁃，ˌ¸‹›ʺˈʻ¦‐⠀‰‑≤≥‖"
    "◆●■►▼▲▴∆▻¡★☆✱ːº。¯˜¥≈†：∼⁄・♡✓⊕․．⋅÷１‟；،、¨◦˚"
    "゜ʼ≖ʼ¤℃√！【】‿∞➤～۩☛₨➩☻๑٪♥《‘©﴿٬？▷♫∟™ª₪®「—❖"
    "」﴾》"
)
EMOJI = list(emoji.EMOJI_DATA.keys())
SPECIAL_CHARACTERS = set(MAIN_SPECIAL_CHARACTERS + OTHER_SPECIAL_CHARACTERS)
SPECIAL_CHARACTERS.update(EMOJI)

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

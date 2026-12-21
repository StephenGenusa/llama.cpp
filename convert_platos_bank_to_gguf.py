#!/usr/bin/env python3
"""Convert a platos-key v0.12.1 SubjectDeltaBank (.npz) + optional InHookUncertaintyGate (.npz) to .platos.gguf."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Prefer in-tree gguf-py
_GGUF_PY = Path(__file__).resolve().parent / "gguf-py"
if _GGUF_PY.is_dir():
    sys.path.insert(0, str(_GGUF_PY))

import gguf

PLATOS_FORMAT_VERSION = "0.12.1"
INT4_GROUP_SIZE = 64

PLATOS_ENTRY_EXACT_CASE = 0x01
PLATOS_ENTRY_SKIP_MATCH = 0x02

_VALID_ALPHA_SCHEDULES = ("fixed", "power", "linear", "sigmoid")
_RECIPIENT_KEY_RE = re.compile(r"(R_.+?_L\d+)")

# Matches platos-key-for-humans v0.12.1 matcher.py (used when platos_key is not installed)
_DEFAULT_COMMON_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
        "her", "was", "one", "our", "out", "day", "get", "has", "him", "his",
        "how", "man", "new", "now", "old", "see", "two", "way", "who", "may",
        "its", "she", "use", "what", "when", "where", "which", "that", "this",
        "with", "from", "they", "have", "been", "more", "will", "about", "into",
        "over", "after", "most", "also", "made", "many", "time", "first", "year",
        "years", "other", "some", "such", "than", "then", "them", "these", "those",
        "only", "very", "just", "well", "back", "even", "good", "high", "long",
        "much", "same", "take", "part", "work", "life", "world", "people", "state",
        "city", "country", "name", "place", "house", "school", "home", "water",
        "light", "power", "order", "point", "group", "family", "music", "film",
        "book", "game", "song", "album", "band", "team", "river", "island", "king",
        "queen", "war", "peace", "love", "gold", "red", "blue", "green",
        "black", "white", "north", "south", "east", "west", "spring", "summer",
        "winter", "fall", "march", "april", "june", "july", "august", "monday",
        "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "air", "art", "age", "act", "bar", "bay", "box", "car", "cat", "dog",
        "end", "eye", "far", "few", "fun", "god", "hat", "ice", "job", "key",
        "law", "let", "lot", "low", "map", "men", "net", "oil", "own", "pay",
        "per", "pop", "pro", "put", "run", "say", "sea", "set", "sir", "son",
        "sun", "tax", "top", "try", "van", "win", "yes", "yet", "zero",
        "answer", "question", "sentence", "language", "capital", "company",
        "university", "national", "international", "american", "english",
        "french", "german", "spanish", "russian", "chinese", "japanese",
        "general", "major", "public", "social", "system", "model", "human",
        "animal", "plant", "earth", "space", "science", "history", "nature",
        "energy", "force", "sound", "heat", "mass", "cell", "blood", "body",
        "food", "hand", "head", "heart", "mind", "word", "line", "side",
        "area", "form", "case", "fact", "idea", "kind", "list", "plan",
        "role", "rule", "sign", "site", "size", "step", "term", "test",
        "type", "unit", "view", "week", "month", "story", "paper", "money",
        "price", "value", "level", "rate", "data", "code", "file", "text",
        "true", "false", "none", "null", "unknown", "another",
    }
)

_TIERED_COMMON_WORDS: frozenset[str] = _DEFAULT_COMMON_STOPWORDS | frozenset(
    {
        "a", "an", "as", "at", "be", "by", "do", "go", "he", "i", "if", "in", "is", "it",
        "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we",
        "above", "across", "action", "again", "against", "ahead", "almost",
        "alone", "along", "already", "always", "among", "amount", "ancient", "angel",
        "angry", "apple", "around", "audience", "author", "away", "baby", "bad", "ball", "bank", "base",
        "bat", "battle", "beach", "bear", "beat", "beauty", "become", "bed", "before", "begin",
        "beginning", "behind", "being", "below", "best", "better", "between", "beyond", "big", "bill",
        "bird", "birth", "bit", "blade", "blind", "block", "board", "boat", "born", "both", "bottle", "bottom",
        "bow", "boy", "brain", "branch", "bread", "break", "breast", "bridge", "bright", "bring", "brother",
        "brown", "build", "burn", "business", "cage", "call", "camp", "card", "care", "carry",
        "catch", "cause", "center", "centre", "century", "certain", "chain", "chair",
        "chance", "change", "channel", "chapter", "character", "charge", "check", "chicken", "chief",
        "child", "children", "choice", "christmas", "church", "circle", "class", "clean", "clear",
        "clock", "close", "cloud", "club", "coast", "cold", "color", "colour", "come",
        "common", "complete", "computer", "control", "conversation", "cool", "copy", "corner", "cost", "could", "count",
        "county", "couple", "course", "court", "cover", "cream", "create", "crime", "cross", "crowd",
        "crown", "cry", "cube", "culture", "cup", "current", "cut", "dance", "danger", "dark",
        "daughter", "dead", "deal", "dear", "death", "deep", "defense", "degree", "design",
        "desire", "detail", "devil", "die", "different", "direct", "director", "dirt", "dirty",
        "disease", "distance", "district", "doctor", "door", "double", "down", "dragon",
        "drama", "draw", "dream", "dress", "drink", "drive", "drop", "drug", "dry", "duck", "dust",
        "duty", "each", "ear", "early", "easy", "eat", "edge", "edition", "education",
        "effect", "effort", "egg", "either", "election", "electric", "element",
        "eleven", "else", "empire", "empty", "enemy", "engine", "enough", "enter", "equal",
        "escape", "evening", "event", "ever", "every", "evil", "exact", "example", "exchange",
        "exist", "experience", "extra", "face", "factor", "fail", "fair", "faith", "falling",
        "fame", "famous", "farm", "fast", "fat", "father", "fault", "fear", "feature",
        "federal", "feed", "feel", "feeling", "female", "field", "fifteen", "fifth", "fifty",
        "fight", "figure", "fill", "final", "find", "fine", "finger", "finish", "fire", "firm",
        "fish", "fix", "flag", "flat", "flight", "floor", "flow", "flower", "fly",
        "focus", "follow", "foot", "football", "foreign", "forest", "forever", "forget",
        "former", "fort", "fortune", "forty", "forward", "fossil", "found", "foundation", "frame", "free",
        "freedom", "fresh", "friend", "front", "fruit", "full", "function", "fund", "funny",
        "future", "gain", "garden", "gas", "gate", "gather", "generation", "gentle", "ghost",
        "giant", "gift", "girl", "give", "glass", "global", "glory", "goal", "golden", "gone",
        "government", "grace", "grade", "grand", "grant", "grass", "grave", "gray", "great",
        "grey", "ground", "grow", "growth", "guard", "guess", "guest", "guide", "gun", "guy",
        "hair", "half", "hall", "hang", "happen", "happy", "harbor", "hard", "harm", "hate",
        "health", "hear", "heaven", "heavy", "height", "hell", "hello", "help", "here",
        "hero", "hide", "hill", "hit", "hold", "hole", "holiday", "holy", "honest", "honey",
        "honor", "honour", "hope", "horse", "hospital", "host", "hot", "hotel", "hour", "huge",
        "hundred", "hunt", "hunter", "hurry", "hurt", "husband", "ideal", "image", "imagine",
        "impact", "important", "include", "income", "increase", "independent", "index",
        "industry", "info", "information", "inside", "instead", "interest", "iron", "issue",
        "item", "jacket", "jail", "jam", "jazz", "join", "joint", "joke", "journal", "journey",
        "joy", "judge", "jump", "jungle", "junior", "justice", "keep", "kick", "kid", "kill",
        "killer", "kingdom", "kiss", "kitchen", "knee", "knife", "knight", "knock", "know",
        "knowledge", "label", "labor", "labour", "lack", "lady", "lake", "lamp", "land",
        "lane", "large", "last", "late", "later", "laugh", "launch", "layer", "lead", "leader",
        "league", "learn", "least", "leather", "leave", "left", "leg", "legal", "legend",
        "length", "less", "lesson", "letter", "liberty", "library", "license", "lie", "lift",
        "limit", "link", "lion", "lip", "liquid", "listen", "little", "live", "living", "load",
        "loan", "local", "lock", "logic", "lonely", "look", "loop", "lord", "lose", "loss",
        "lost", "loud", "lover", "lower", "loyal", "luck", "lucky", "lunch", "machine", "mad",
        "magic", "mail", "main", "make", "male", "mall", "manage", "manager", "manner",
        "mark", "market", "marriage", "marry", "mask", "master", "match", "material",
        "matter", "maximum", "meal", "mean", "meaning", "measure", "meat", "media", "medical",
        "medicine", "medium", "meet", "meeting", "member", "memory", "mental", "mention",
        "menu", "mercy", "metal", "meter", "method", "mice", "middle", "midnight", "might", "mile",
        "military", "milk", "million", "mine", "mineral", "minimum", "minister", "minor",
        "minute", "miracle", "mirror", "miss", "mission", "mistake", "mix", "mobile", "mode",
        "modern", "moment", "monkey", "monster", "moon", "moral", "morning", "mother",
        "motion", "motor", "mount", "mountain", "mouse", "mouth", "move", "movement", "movie",
        "murder", "muscle", "museum", "mutual", "mystery", "myth", "naked", "narrow", "nation",
        "native", "natural", "near", "nearly", "necessary", "neck", "need", "negative",
        "neighbor", "neither", "nerve", "nest", "network", "neutral", "never", "news", "next",
        "nice", "night", "noble", "noise", "normal", "nose", "note", "nothing",
        "notice", "novel", "nuclear", "number", "nurse", "object", "observe", "obtain",
        "obvious", "occasion", "occupation", "ocean", "odd", "offer", "office", "officer",
        "official", "often", "okay", "once", "onto", "open", "opening", "opera", "operate",
        "operation", "opinion", "opposite", "option", "orange", "orbit", "ordinary", "organ",
        "organic", "origin", "original", "ought", "outside", "oven", "overall", "owner",
        "pace", "pack", "package", "page", "pain", "paint", "painter", "painting", "pair",
        "palace", "pale", "palm", "panel", "panic", "parade", "paradise", "parent", "park",
        "parliament", "partner", "party", "pass", "passage", "passenger", "passion", "past",
        "patch", "path", "patient", "pattern", "pause", "payment", "peak", "pearl", "pen",
        "penalty", "pencil", "penny", "percent", "perfect", "perform", "performance", "perhaps",
        "period", "permanent", "permit", "person", "personal", "phase", "phone", "photo",
        "phrase", "physical", "piano", "pick", "picture", "piece", "pig", "pile", "pilot",
        "pin", "pine", "pink", "pipe", "pirate", "pit", "pitch", "pizza", "plain", "plane",
        "planet", "plastic", "plate", "platform", "play", "player", "pleasant", "please",
        "pleasure", "plenty", "plot", "plug", "plus", "pocket", "poem", "poet", "poetry",
        "poison", "pole", "police", "policy", "polish", "polite", "political", "politics",
        "poll", "pollution", "pond", "pool", "poor", "popular", "population", "porch", "port",
        "portion", "portrait", "pose", "position", "positive", "possess", "possible", "post",
        "pot", "potato", "potential", "pound", "pour", "poverty", "powder", "practice",
        "praise", "pray", "prayer", "predict", "prefer", "pregnant", "premier", "prepare",
        "presence", "present", "preserve", "president", "press", "pressure", "pretty",
        "prevent", "previous", "pride", "priest", "primary", "prime", "prince", "princess",
        "principal", "principle", "print", "prior", "prison", "prisoner", "privacy", "private",
        "prize", "probably", "problem", "procedure", "proceed", "process", "produce", "producer",
        "product", "production", "profession", "professor", "profile", "profit", "program",
        "progress", "project", "promise", "promote", "proof", "proper", "property", "proposal",
        "propose", "prospect", "protect", "protection", "protein", "protest", "proud", "prove",
        "provide", "province", "provision", "psych", "pub", "publish", "pull", "pump", "punch",
        "punish", "pupil", "purchase", "pure", "purple", "purpose", "pursue", "push", "puzzle",
        "quality", "quantity", "quarter", "quest", "quick", "quiet", "quit", "quite", "quote",
        "rabbit", "race", "racial", "rack", "radar", "radio", "rage", "raid", "rail", "railway",
        "rain", "rainbow", "raise", "rally", "ranch", "random", "range", "rank", "rapid", "rare",
        "rat", "rather", "ratio", "raw", "ray", "razor", "reach", "react", "reaction", "read", "reader",
        "reading", "ready", "real", "reality", "realize", "really", "realm", "rear", "reason",
        "rebel", "recall", "receive", "recent", "recipe", "recognize", "recommend", "record",
        "recover", "recovery", "recruit", "reduce", "refer", "reference", "reflect", "reform",
        "refuge", "refuse", "regard", "regime", "region", "regional", "register", "regret",
        "regular", "reject", "relate", "relation", "relative", "relax", "release", "relevant",
        "relief", "religion", "religious", "rely", "remain", "remark", "remedy", "remember",
        "remind", "remote", "remove", "rent", "repair", "repeat", "replace", "reply", "report",
        "reporter", "represent", "republic", "request", "require", "rescue", "research",
        "reserve", "resident", "resist", "resolve", "resort", "resource", "respect", "respond",
        "response", "rest", "restaurant", "restore", "restrict", "result", "resume", "retail",
        "retain", "retire", "retreat", "return", "reveal", "revenge", "revenue", "reverse",
        "review", "revolution", "reward", "rhythm", "rice", "rich", "rid", "ride", "rider",
        "ridge", "rifle", "right", "ring", "riot", "rise", "risk", "ritual", "rival", "road",
        "roar", "rob", "robe", "robot", "rock", "rocket", "rod", "roll", "romance", "romantic",
        "roof", "room", "root", "rope", "rose", "rough", "round", "route", "routine", "row",
        "royal", "rub", "rubber", "rude", "rug", "ruin", "ruler", "rumor", "runner", "running",
        "rural", "rush", "rust", "sacred", "sacrifice", "sad", "saddle", "safe", "safety",
        "sage", "sail", "sailor", "saint", "sake", "salad", "salary", "sale", "salmon", "salon",
        "salt", "salute", "sample", "sand", "sandwich", "satellite", "satisfy", "sauce", "save",
        "saving", "scale", "scan", "scandal", "scare", "scarf", "scatter", "scene", "schedule",
        "scheme", "scholar", "score", "scout", "scrap", "scratch", "scream", "screen", "screw",
        "script", "sculpture", "seal", "search", "season", "seat", "second", "secret",
        "secretary", "section", "sector", "secure", "security", "seed", "seek", "seem", "seize",
        "select", "selection", "self", "sell", "senate", "senator", "send", "senior", "sense",
        "sensitive", "separate", "sequence", "series", "serious", "servant", "serve", "server",
        "service", "session", "setting", "settle", "several", "severe", "sex",
        "shade", "shadow", "shaft", "shake", "shall", "shallow", "shame", "shape", "share",
        "shark", "sharp", "shatter", "shave", "sheep", "sheer", "sheet", "shelf", "shell",
        "shelter", "shepherd", "sheriff", "shield", "shift", "shine", "ship", "shirt", "shock",
        "shoe", "shoot", "shop", "shore", "short", "shot", "should", "shoulder", "shout",
        "show", "shower", "shrink", "shut", "shuttle", "shy", "sick", "siege", "sigh", "sight",
        "signal", "signature", "silence", "silent", "silk", "silly", "silver", "similar",
        "simple", "simply", "sin", "since", "sing", "singer", "single", "sink", "sister", "sit",
        "situation", "sixteen", "sixth", "sixty", "skeleton", "sketch", "ski", "skill",
        "skin", "skip", "skirt", "skull", "sky", "slab", "slam", "slap", "slave", "slavery",
        "sleep", "sleeve", "slice", "slide", "slight", "slim", "slip", "slope", "slot", "slow",
        "small", "smart", "smash", "smell", "smile", "smoke", "smooth", "snake", "snap",
        "snatch", "sneak", "snow", "soak", "soap", "soar", "soccer", "society", "sock",
        "socket", "soda", "sofa", "soft", "software", "soil", "solar", "soldier", "sole",
        "solid", "solo", "solution", "solve", "somebody", "someday", "somehow", "someone",
        "something", "sometimes", "somewhat", "somewhere", "soon", "sore", "sorrow", "sorry",
        "sort", "soul", "soup", "sour", "source", "southern", "sovereign", "soviet", "sow",
        "span", "spare", "spark", "speak", "speaker", "spear", "special", "species", "specific",
        "specimen", "spectacle", "spectrum", "speech", "speed", "spell", "spend", "sphere",
        "spice", "spider", "spike", "spill", "spin", "spine", "spiral", "spirit", "spiritual",
        "spit", "spite", "splash", "split", "spoil", "sponsor", "spoon", "sport", "spot",
        "spouse", "spray", "spread", "sprint", "spy", "squad", "square", "squeeze", "stab",
        "stable", "stack", "stadium", "staff", "stage", "stain", "stair", "stake", "stale",
        "stalk", "stall", "stamp", "stand", "standard", "standing", "star", "stare", "stark",
        "start", "starve", "statement", "station", "statue", "status", "stay", "steady",
        "steak", "steal", "steam", "steel", "steep", "steer", "stem", "stereo", "stern", "stew",
        "stick", "sticky", "stiff", "still", "sting", "stir", "stitch", "stock", "stomach",
        "stone", "stool", "stop", "storage", "store", "storm", "stout", "stove", "straight",
        "strain", "strand", "strange", "stranger", "strap", "strategy", "straw", "stray",
        "streak", "stream", "street", "strength", "stress", "stretch", "strict", "stride",
        "strike", "string", "strip", "stripe", "strive", "stroke", "stroll", "strong",
        "structure", "struggle", "stubborn", "stuck", "student", "studio", "study", "stuff",
        "stumble", "stump", "stun", "stupid", "sturdy", "style", "subject", "submit",
        "subscribe", "substance", "subtle", "suburb", "succeed", "success", "suck", "sudden",
        "sue", "suffer", "sugar", "suggest", "suit", "suitable", "suite", "sum", "summary",
        "summit", "summon", "super", "superior", "supervise", "supper", "supply", "support",
        "suppose", "supreme", "sure", "surf", "surface", "surge", "surgeon", "surgery",
        "surplus", "surprise", "surrender", "surround", "survey", "survive", "suspect",
        "suspend", "sustain", "swallow", "swamp", "swan", "swap", "swarm", "sway", "swear",
        "sweat", "sweater", "sweep", "sweet", "swell", "swift", "swim", "swing", "switch",
        "sword", "symbol", "sympathy", "symptom", "syndrome", "table", "tablet", "tackle",
        "tactic", "tag", "tail", "tailor", "talent", "talk", "tall", "tame", "tank", "tap",
        "tape", "target", "tariff", "task", "taste", "tattoo", "tavern", "taxi", "tea",
        "teach", "teacher", "teaching", "tear", "tease", "technical", "technique", "technology",
        "teen", "teeth", "telephone", "telescope", "television", "tell", "temper", "temple",
        "temporary", "tempt", "tenant", "tend", "tender", "tennis", "tenor", "tense", "tension",
        "tent", "tenth", "terminal", "terrace", "terrain", "terrible", "territory", "terror",
        "testimony", "texture", "thank", "theater", "theatre", "theft", "their",
        "theme", "themselves", "theory", "therapy", "there", "therefore", "thermal", "thesis",
        "thick", "thief", "thigh", "thin", "thing", "think", "thinking", "third", "thirst",
        "thirteen", "thirty", "thorn", "thorough", "though", "thought", "thousand", "thread",
        "threat", "threshold", "thrift", "thrill", "thrive", "throat", "throne", "through",
        "throw", "thrust", "thumb", "thunder", "thus", "ticket", "tide", "tidy", "tie",
        "tiger", "tight", "tile", "till", "tilt", "timber", "timid", "tin", "tiny", "tip",
        "tire", "tired", "tissue", "title", "toast", "tobacco", "today", "toe", "together",
        "toilet", "token", "tolerate", "toll", "tomato", "tomb", "tomorrow", "ton", "tone",
        "tongue", "tonight", "too", "tool", "tooth", "topic", "torch", "tornado", "torpedo",
        "torrent", "tortoise", "torture", "toss", "total", "touch", "tough", "tour", "tourist",
        "tournament", "tow", "toward", "towards", "towel", "tower", "town", "toxic", "toy",
        "trace", "track", "tractor", "trade", "tradition", "traffic", "tragedy", "tragic",
        "trail", "trailer", "train", "trainer", "training", "trait", "traitor", "tram",
        "trample", "trance", "transfer", "transform", "transit", "translate", "transmit",
        "transport", "trap", "trash", "trauma", "travel", "tray", "tread", "treason",
        "treasure", "treasury", "treat", "treaty", "tree", "trek", "tremble", "trench",
        "trend", "trial", "triangle", "tribal", "tribe", "tribute", "trick", "trigger", "trim",
        "trinity", "trio", "trip", "triple", "triumph", "trivial", "troll", "troop", "trophy",
        "tropical", "trot", "trouble", "trough", "trousers", "trout", "truce", "truck",
        "truly", "trumpet", "trunk", "trust", "truth", "tub", "tube", "tuck", "tuft", "tug",
        "tuition", "tulip", "tumble", "tumor", "tuna", "tune", "tunic", "tunnel", "turban",
        "turbine", "turf", "turkey", "turmoil", "turn", "turtle", "tusk", "tutor", "tuxedo",
        "twelve", "twenty", "twice", "twig", "twilight", "twin", "twine", "twinkle", "twirl",
        "twist", "twitch", "tycoon", "tyrant", "ugly", "ultimate", "ultra", "umbrella",
        "umpire", "unable", "unanimous", "uncertain", "uncle", "under", "undergo",
        "underground", "underline", "undermine", "understand", "undertake", "undo", "uneasy",
        "unfair", "unfold", "unhappy", "unicorn", "uniform", "unify", "union", "unique",
        "unite", "united", "unity", "universal", "universe", "unless", "unlike", "unlikely",
        "unload", "unlock", "unlucky", "unpack", "unpleasant", "unreal", "unrest", "unroll",
        "unsafe", "unseen", "unsteady", "untidy", "untie", "until", "untold", "unusual",
        "unveil", "unwanted", "unwell", "unwilling", "unwind", "unwise", "unworthy", "unwrap",
        "upbeat", "update", "upgrade", "upheaval", "uphill", "uphold", "upkeep", "upland",
        "uplift", "upload", "upon", "upper", "upright", "uprising", "uproar", "uproot",
        "upset", "upshot", "upside", "upstairs", "upstart", "upstream", "uptake", "uptown",
        "upturn", "upward", "uranium", "urban", "urchin", "urge", "urgent", "urine", "urn",
        "usage", "useful", "useless", "user", "usher", "usual", "usually", "utensil",
        "utility", "utilize", "utmost", "utopia", "utter", "vacant", "vacation", "vaccine",
        "vacuum", "vague", "vain", "vale", "valet", "valiant", "valid", "valley", "valor",
        "valuable", "valve", "vampire", "vandal", "vane", "vanguard", "vanilla", "vanish",
        "vanity", "vantage", "vapor", "variable", "variant", "variation", "varied", "variety",
        "various", "varnish", "varsity", "vary", "vase", "vast", "vat", "vault", "veal",
        "vector", "veer", "vegan", "vegetable", "vehicle", "veil", "vein", "velvet", "vendor",
        "veneer", "venom", "vent", "venture", "venue", "verb", "verbal", "verdict", "verge",
        "verify", "vermin", "versatile", "verse", "version", "versus", "vertical", "vessel",
        "vest", "vet", "veteran", "veto", "vex", "via", "viable", "vial", "vibe", "vibrant",
        "vibrate", "vicar", "vice", "vicinity", "vicious", "victim", "victor", "victory",
        "video", "vigil", "vigor", "vile", "villa", "village", "villain", "vine", "vinegar",
        "vineyard", "vintage", "viola", "violate", "violence", "violent", "violet", "violin",
        "viper", "viral", "virgin", "virtual", "virtue", "virus", "visa", "viscount", "vise",
        "visible", "vision", "visit", "visitor", "visor", "vista", "visual", "vital", "vitamin",
        "vivid", "vixen", "vocal", "vocation", "vodka", "vogue", "voice", "void", "volatile",
        "volcano", "volley", "volt", "voltage", "volume", "voluntary", "volunteer", "vomit",
        "voodoo", "vortex", "vote", "voter", "vouch", "voucher", "vow", "vowel", "voyage",
        "vulgar", "vulture", "wad", "waddle", "wade", "wafer", "waffle", "waft", "wag", "wage",
        "wager", "wagon", "waif", "wail", "waist", "wait", "waiter", "waitress", "waive",
        "wake", "walk", "walker", "wall", "wallet", "wallop", "wallow", "walnut", "walrus",
        "waltz", "wand", "wander", "wane", "want", "wanton", "ward", "warden", "wardrobe",
        "ware", "warehouse", "warfare", "warm", "warmth", "warn", "warning", "warp", "warrant",
        "warren", "warrior", "wart", "wary", "wash", "washer", "wasp", "waste", "watch",
        "watchdog", "watcher", "watchful", "watchman", "waterfall", "waterfront", "watermark",
        "watermelon", "waterproof", "watershed", "waterway", "watt", "wave", "waver", "wax",
        "wayfarer", "waylay", "wayside", "wayward", "weak", "weaken", "weakling", "weakness",
        "wealth", "wealthy", "wean", "weapon", "wear", "weary", "weasel", "weather", "weave",
        "weaver", "web", "webcam", "weblog", "website", "wed", "wedding", "wedge", "weed",
        "weekday", "weekend", "weekly", "weep", "weigh", "weight", "weird", "welcome", "weld",
        "welder", "welfare", "wellbeing", "wellness", "welt", "wench", "western", "wet",
        "wetland", "whack", "whale", "wharf", "whatever", "wheat", "wheedle", "wheel",
        "wheelbarrow", "wheelchair", "wheeze", "whelp", "whence", "whenever",
        "whereas", "whereby", "wherein", "whereof", "wherever", "whet", "whether", "whey",
        "whichever", "whiff", "while", "whim", "whimper", "whimsical", "whine",
        "whinny", "whip", "whiplash", "whir", "whirl", "whirlpool", "whirlwind", "whisk",
        "whisker", "whiskey", "whisky", "whisper", "whistle", "whit", "whiten", "whitewash",
        "whither", "whittle", "whiz", "whoever", "whole", "wholesale", "wholesome",
        "wholly", "whom", "whoop", "whopper", "whore", "whorl", "whose", "why", "wick",
        "wicked", "wicker", "wicket", "wide", "widen", "widespread", "widow", "widower",
        "width", "wield", "wife", "wig", "wiggle", "wild", "wildcat", "wilderness", "wildfire",
        "wildlife", "wile", "willful", "willing", "willow", "wilt", "wily", "wimp",
        "wince", "winch", "wind", "windfall", "windmill", "window", "windpipe", "windshield",
        "windy", "wine", "winery", "wing", "wingspan", "wink", "winner", "winning", "winnow",
        "winsome", "wintry", "wipe", "wiper", "wire", "wireless", "wiretap", "wiring", "wiry",
        "wisdom", "wise", "wisecrack", "wish", "wishful", "wisp", "wispy", "wistful", "wit",
        "witch", "witchcraft", "withdraw", "withdrawal", "wither", "withhold",
        "within", "without", "withstand", "witness", "witticism", "witty", "wizard", "wizardry",
        "wobble", "woe", "woeful", "wok", "wolf", "woman", "womanhood", "womb", "women",
        "wonder", "wonderful", "wonderland", "wondrous", "wonky", "wont", "woo", "wood",
        "woodchuck", "woodcutter", "wooded", "wooden", "woodland", "woodpecker", "woodshed",
        "woodwork", "woody", "woof", "wool", "woolen", "woolly", "woozy", "wording", "wordplay",
        "wordy", "workable", "workaholic", "workbench", "workbook", "workday", "worker",
        "workforce", "workhouse", "working", "workload", "workman", "workout", "workplace",
        "workshop", "workspace", "workstation", "worldwide", "worm", "worn", "worry", "worse",
        "worsen", "worship", "worst", "worth", "worthless", "worthwhile", "worthy", "would",
        "wound", "wraith", "wrangle", "wrap", "wrapper", "wrapping", "wrath", "wreak",
        "wreath", "wreathe", "wreck", "wreckage", "wrecker", "wren", "wrench", "wrest",
        "wrestle", "wrestler", "wretch", "wretched", "wriggle", "wring", "wringer", "wrinkle",
        "wrist", "wristband", "wristwatch", "writ", "write", "writer", "writhe", "writing",
        "written", "wrong", "wrongdoer", "wrongdoing", "wrongful", "wrought", "wry",
        "yacht", "yak", "yam", "yank", "yap", "yard", "yardstick", "yarn", "yawn", "yearbook",
        "yearly", "yearn", "yearning", "yeast", "yell", "yellow", "yelp", "yen", "yeoman",
        "yesterday", "yew", "yield", "yodel", "yoga", "yogi", "yogurt", "yoke", "yokel",
        "yolk", "yonder", "yore", "young", "youngster", "your", "yours", "yourself", "youth",
        "youthful", "yowl", "yucca", "yule", "yummy", "zap", "zeal", "zealot", "zealous",
        "zebra", "zenith", "zephyr", "zeppelin", "zest", "zigzag", "zilch", "zinc", "zing",
        "zip", "zipper", "zircon", "zither", "zodiac", "zombie", "zone", "zoo", "zoology",
        "zoom", "zucchini",
    }
)

_TIERED_DETERMINERS: frozenset[str] = frozenset(
    {
        "the", "a", "an", "my", "your", "our", "his", "her", "its",
        "this", "that", "these", "those", "some", "any", "every", "each", "all", "no",
    }
)


def _is_common_word(word: str, common_words: frozenset[str]) -> bool:
    if not word or word.isdigit():
        return True
    if word in common_words:
        return True
    if word.endswith("'s") and word[:-2] in common_words:
        return True
    if len(word) >= 4:
        if word.endswith("s") and word[:-1] in common_words:
            return True
        if word.endswith("es") and word[:-2] in common_words:
            return True
        if word.endswith("ies") and (word[:-3] + "y") in common_words:
            return True
        if word.endswith("ed") and (word[:-2] in common_words or word[:-1] in common_words):
            return True
        if word.endswith("ing") and (word[:-3] in common_words or (word[:-3] + "e") in common_words):
            return True
        if word.endswith("er") and (word[:-2] in common_words or word[:-1] in common_words):
            return True
        if word.endswith("est") and (word[:-3] in common_words or word[:-2] in common_words):
            return True
        if word.endswith("ly") and word[:-2] in common_words:
            return True
    return False


def _needs_exact_case(surface: str, common_words: frozenset[str] = _TIERED_COMMON_WORDS) -> bool:
    if surface == surface.lower():
        return False
    if not any(ch.isspace() for ch in surface) and any(tok in surface for tok in (".", "::", "->", "_")):
        return False
    words = surface.split()
    if len(words) < 2:
        return True
    cleaned = [w.strip(".,;:'\"-()[]").lower() for w in words]
    if len(cleaned) == 2 and cleaned[0] in _TIERED_DETERMINERS:
        return True
    return all(_is_common_word(cw, common_words) for cw in cleaned)


def _entry_flags(surface: str, *, min_length: int, use_denylist: bool) -> int:
    norm = " ".join(surface.split())
    flags = 0
    if not norm or len(norm) < min_length or (use_denylist and norm.lower() in _DEFAULT_COMMON_STOPWORDS):
        flags |= PLATOS_ENTRY_SKIP_MATCH
    if norm and _needs_exact_case(norm):
        flags |= PLATOS_ENTRY_EXACT_CASE
    return flags


def _model_slug(model_id: str) -> str:
    raw = str(model_id).strip().rstrip("/\\")
    if "/" in raw or "\\" in raw:
        raw = re.split(r"[/\\]", raw)[-1]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", raw)
    return re.sub(r"-{2,}", "-", slug).strip("-")


def _auto_discover_gate(bank_npz: Path, recipient_model: str, recipient_layer: int) -> Path | None:
    candidates: list[str] = []
    m = _RECIPIENT_KEY_RE.search(bank_npz.name)
    if m:
        candidates.append(f"G_{m.group(1)}_inhook.npz")
    if recipient_model:
        slug = _model_slug(recipient_model)
        if slug:
            cname = f"G_R_{slug}_L{recipient_layer}_inhook.npz"
            if cname not in candidates:
                candidates.append(cname)
    search_dirs = [bank_npz.parent, bank_npz.parent.parent / "gates"]
    for d in search_dirs:
        for cname in candidates:
            cand = d / cname
            if cand.is_file():
                return cand
    return None


def _load_gate(path: Path, expected_d: int, expected_layer: int) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as g:
        w_last = np.ascontiguousarray(g["w_last"], dtype=np.float32).reshape(-1)
        w_subj = np.ascontiguousarray(g["w_subj"], dtype=np.float32).reshape(-1)
        bias = float(g["bias"])
        layer = int(g["layer"])
        if w_last.shape != (expected_d,) or w_subj.shape != (expected_d,):
            raise ValueError(
                f"Gate shape mismatch: w_last={w_last.shape}, w_subj={w_subj.shape}, expected ({expected_d},)"
            )
        if not math.isfinite(bias) or not np.all(np.isfinite(w_last)) or not np.all(np.isfinite(w_subj)):
            raise ValueError("Gate weights and bias must be finite")
        if layer != expected_layer:
            raise ValueError(f"Gate layer ({layer}) != bank recipient_layer ({expected_layer})")
    return {"w_last": w_last, "w_subj": w_subj, "bias": bias}


def convert_bank(
    bank_npz: Path,
    out_gguf: Path,
    *,
    gate_npz: Path | str | None = None,
    write_locus: str | None = None,
    patch_span: str | None = None,
    alpha_override: float | None = None,
    threshold_override: float | None = None,
    alpha_schedule: str | None = None,
    alpha_gamma: float | None = None,
    tiered_case: bool | None = None,
    min_length: int = 3,
    use_denylist: bool = True,
) -> Path:
    with np.load(bank_npz, allow_pickle=False) as d:
        kind = str(d["subject_bank_kind"]) if "subject_bank_kind" in d.files else "subject_delta_bank"
        if kind != "subject_delta_bank":
            raise ValueError(f"Unsupported archive kind: {kind!r}")

        storage = str(d["storage"])
        subjects: list[str] = [str(s) for s in json.loads(str(d["subjects"]))]
        recipient_layer = int(d["recipient_layer"])
        hidden_size = int(d["hidden_size"])
        alpha = float(alpha_override) if alpha_override is not None else float(d["alpha"])
        tau_raw = float(d["confidence_threshold"])
        threshold = float(threshold_override) if threshold_override is not None else tau_raw
        donor_model = str(d["donor_model"]) if "donor_model" in d.files else ""
        recipient_model = str(d["recipient_model"]) if "recipient_model" in d.files else ""
        donor_layer = int(d["donor_layer"]) if "donor_layer" in d.files else -1
        metadata: dict[str, Any] = json.loads(str(d["metadata"])) if "metadata" in d.files else {}

        vectors = np.array(d["vectors"], copy=True)
        scales = np.array(d["scales"], copy=True) if "scales" in d.files else None
        pca_mean = np.array(d["pca_mean"], copy=True) if "pca_mean" in d.files else None
        pca_comp = np.array(d["pca_components"], copy=True) if "pca_components" in d.files else None

    if len(subjects) == 0:
        raise ValueError("SubjectDeltaBank has 0 subjects")
    if recipient_layer < 1 or hidden_size < 1:
        raise ValueError(f"Invalid geometry: recipient_layer={recipient_layer}, hidden_size={hidden_size}")
    if not math.isfinite(alpha):
        raise ValueError(f"Non-finite alpha: {alpha}")
    if not math.isnan(threshold) and not math.isfinite(threshold):
        raise ValueError(f"Non-finite confidence_threshold: {threshold}")
    if not math.isnan(threshold) and threshold < 0.0:
        threshold = float("nan")

    sched = alpha_schedule or str(metadata.get("alpha_schedule") or "fixed")
    if sched not in _VALID_ALPHA_SCHEDULES:
        raise ValueError(f"Unsupported alpha_schedule: {sched!r}; expected one of {_VALID_ALPHA_SCHEDULES}")
    gamma = float(alpha_gamma) if alpha_gamma is not None else float(metadata.get("alpha_gamma", 0.5))
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"Invalid alpha_gamma: {gamma}; expected finite >= 0")
    eff_tiered_case = bool(metadata.get("tiered_case", False)) if tiered_case is None else bool(tiered_case)

    # Reconstruct pca_fp16 to fp16 so C++ only decodes direct row formats
    if storage == "pca_fp16":
        if pca_mean is None or pca_comp is None:
            raise ValueError("pca_fp16 bank missing pca_mean or pca_components")
        recon = (vectors.astype(np.float32) @ pca_comp.astype(np.float32)) + pca_mean.astype(np.float32)[None, :]
        vectors = np.ascontiguousarray(recon, dtype=np.float16)
        scales = None
        storage = "fp16"

    n_subj = len(subjects)
    if vectors.ndim != 2 or vectors.shape[0] != n_subj:
        raise ValueError(f"Expected vectors shape ({n_subj}, cols), got {vectors.shape}")

    if storage == "int8":
        if vectors.shape != (n_subj, hidden_size):
            raise ValueError(f"int8 vectors shape {vectors.shape} != ({n_subj}, {hidden_size})")
        if scales is None or scales.shape != (n_subj,):
            raise ValueError(f"int8 scales shape mismatch: expected ({n_subj},)")
        vectors = np.ascontiguousarray(vectors, dtype=np.int8)
        scales = np.ascontiguousarray(scales, dtype=np.float32)
    elif storage == "int4":
        n_groups = (hidden_size + INT4_GROUP_SIZE - 1) // INT4_GROUP_SIZE
        packed_cols = (n_groups * INT4_GROUP_SIZE) // 2
        if vectors.shape != (n_subj, packed_cols):
            raise ValueError(f"int4 vectors shape {vectors.shape} != ({n_subj}, {packed_cols})")
        if scales is None or scales.shape != (n_subj, n_groups):
            raise ValueError(f"int4 scales shape {None if scales is None else scales.shape} != ({n_subj}, {n_groups})")
        # Store packed nibbles as raw I8 bytes (ggml has GGML_TYPE_I8, not U8) and decode via (uint8_t)
        vectors = np.ascontiguousarray(vectors, dtype=np.uint8).view(np.int8)
        # v0.12.1 fp16 underflow guard: clamp zero scales to 1.0
        scales_fp16 = np.ascontiguousarray(scales, dtype=np.float16)
        scales = np.where(scales_fp16 > 0.0, scales_fp16, np.float16(1.0)).astype(np.float16)
    elif storage == "fp16":
        if vectors.shape != (n_subj, hidden_size):
            raise ValueError(f"fp16 vectors shape {vectors.shape} != ({n_subj}, {hidden_size})")
        vectors = np.ascontiguousarray(vectors, dtype=np.float16)
        scales = None
    elif storage == "fp32":
        if vectors.shape != (n_subj, hidden_size):
            raise ValueError(f"fp32 vectors shape {vectors.shape} != ({n_subj}, {hidden_size})")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        scales = None
    else:
        raise ValueError(f"Unsupported storage format: {storage!r}")

    locus = write_locus or str(metadata.get("write_locus") or "bundle")
    if locus not in ("bundle", "ffn_out"):
        raise ValueError(f"Unsupported write_locus: {locus!r}; expected 'bundle' or 'ffn_out'")
    span = patch_span or str(metadata.get("patch_span") or "last")
    if span not in ("last", "all"):
        raise ValueError(f"Unsupported patch_span: {span!r}; expected 'last' or 'all'")

    resolved_gate: Path | None = None
    if gate_npz is not None:
        if str(gate_npz).lower() == "auto":
            resolved_gate = _auto_discover_gate(bank_npz, recipient_model, recipient_layer)
        else:
            resolved_gate = Path(gate_npz)
    gate_data = _load_gate(resolved_gate, hidden_size, recipient_layer) if resolved_gate is not None else None

    eff_min_len = max(0, int(min_length))
    subject_flags = [_entry_flags(s, min_length=eff_min_len, use_denylist=use_denylist) for s in subjects]

    # Extract optional aliases mapping from metadata (matching normalize_subject whitespace folding)
    subj_to_idx = {" ".join(s.split()).lower(): i for i, s in enumerate(subjects)}
    alias_keys: list[str] = []
    alias_targets: list[int] = []
    alias_flags: list[int] = []
    raw_aliases = metadata.get("aliases")
    if isinstance(raw_aliases, dict):
        for al, canon in raw_aliases.items():
            idx = subj_to_idx.get(" ".join(str(canon).split()).lower())
            al_norm = " ".join(str(al).split())
            if idx is not None and al_norm:
                alias_keys.append(al_norm)
                alias_targets.append(idx)
                alias_flags.append(_entry_flags(al_norm, min_length=eff_min_len, use_denylist=use_denylist))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_gguf), arch="platos_bank")
    writer.add_string("general.type", "platos_bank")
    writer.add_uint32("platos.version", 1)
    writer.add_string("platos.format_version", PLATOS_FORMAT_VERSION)
    writer.add_uint32("platos.recipient_layer", recipient_layer)
    writer.add_uint32("platos.hidden_size", hidden_size)
    writer.add_uint32("platos.int4_group_size", INT4_GROUP_SIZE)
    writer.add_string("platos.write_locus", locus)
    writer.add_string("platos.patch_span", span)
    writer.add_string("platos.storage", storage)
    writer.add_float32("platos.alpha", float(alpha))
    writer.add_float32("platos.confidence_threshold", float(threshold))
    writer.add_string("platos.alpha_schedule", sched)
    writer.add_float32("platos.alpha_gamma", float(gamma))
    writer.add_bool("platos.tiered_case", eff_tiered_case)
    writer.add_string("platos.donor_model", donor_model)
    writer.add_string("platos.recipient_model", recipient_model)
    writer.add_int32("platos.donor_layer", donor_layer)

    # Preserve optional v0.12.1 pipeline provenance keys
    for meta_key, gguf_key in (
        ("method", "platos.method"),
        ("catalog_name", "platos.catalog_name"),
        ("mix_hash", "platos.mix_hash"),
    ):
        val = metadata.get(meta_key)
        if isinstance(val, str) and val.strip():
            writer.add_string(gguf_key, val.strip())

    writer.add_array("platos.subjects", subjects)
    writer.add_key_value("platos.subject_flags", subject_flags, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT8)
    if alias_keys:
        writer.add_array("platos.alias_keys", alias_keys)
        writer.add_key_value("platos.alias_targets", alias_targets, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)
        writer.add_key_value("platos.alias_flags", alias_flags, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT8)

    # NumPy (N, cols) -> GGUF ne = [cols, N]
    writer.add_tensor("platos.vectors", vectors)
    if scales is not None:
        writer.add_tensor("platos.scales", scales)

    if gate_data is not None:
        writer.add_bool("platos.has_gate", True)
        writer.add_float32("platos.gate.bias", float(gate_data["bias"]))
        writer.add_tensor("platos.gate.w_last", gate_data["w_last"])
        writer.add_tensor("platos.gate.w_subj", gate_data["w_subj"])
    else:
        writer.add_bool("platos.has_gate", False)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    n_skipped = sum(1 for f in subject_flags if f & PLATOS_ENTRY_SKIP_MATCH)
    n_exact = sum(1 for f in subject_flags if (f & PLATOS_ENTRY_EXACT_CASE) and not (f & PLATOS_ENTRY_SKIP_MATCH))
    print(
        f"Converted {bank_npz.name} -> {out_gguf} ({out_gguf.stat().st_size / 1e6:.2f} MB) | "
        f"v{PLATOS_FORMAT_VERSION} subjects={n_subj} (skipped={n_skipped} exact_tiered={n_exact}) "
        f"aliases={len(alias_keys)} layer=L{recipient_layer} d={hidden_size} "
        f"storage={storage} locus={locus} span={span} alpha={alpha} sched={sched}(gamma={gamma}) "
        f"tiered_case={eff_tiered_case} gate={gate_data is not None}"
    )
    return out_gguf


def main() -> None:
    p = argparse.ArgumentParser(
        description="Convert platos-key v0.12.1 SubjectDeltaBank (.npz) to .platos.gguf"
    )
    p.add_argument("bank_npz", type=Path, help="Input SubjectDeltaBank .npz file")
    p.add_argument("-o", "--outfile", type=Path, required=True, help="Output .platos.gguf path")
    p.add_argument(
        "--gate",
        type=str,
        default=None,
        help="Optional InHookUncertaintyGate .npz path, or 'auto' to discover G_R_*_inhook.npz",
    )
    p.add_argument("--write-locus", choices=("bundle", "ffn_out"), default=None)
    p.add_argument("--patch-span", choices=("last", "all"), default=None)
    p.add_argument("--alpha", type=float, default=None, help="Override default bank alpha")
    p.add_argument("--threshold", type=float, default=None, help="Override confidence threshold (NaN = ungated)")
    p.add_argument("--alpha-schedule", choices=_VALID_ALPHA_SCHEDULES, default=None, help="1-pass gate alpha schedule")
    p.add_argument("--alpha-gamma", type=float, default=None, help="Exponent gamma for power alpha schedule (default: 0.5)")
    p.add_argument(
        "--tiered-case",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable v0.12.1 tiered case-sensitivity matching (default: bank metadata or off)",
    )
    p.add_argument("--min-length", type=int, default=3, help="Minimum surface character length for matching (default: 3, 0 disables)")
    p.add_argument("--no-denylist", action="store_true", help="Disable v0.12.1 common-stopword denylist filtering")
    args = p.parse_args()

    convert_bank(
        args.bank_npz,
        args.outfile,
        gate_npz=args.gate,
        write_locus=args.write_locus,
        patch_span=args.patch_span,
        alpha_override=args.alpha,
        threshold_override=args.threshold,
        alpha_schedule=args.alpha_schedule,
        alpha_gamma=args.alpha_gamma,
        tiered_case=args.tiered_case,
        min_length=args.min_length,
        use_denylist=not args.no_denylist,
    )


if __name__ == "__main__":
    main()

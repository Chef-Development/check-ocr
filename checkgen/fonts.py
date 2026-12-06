"""Printed-form fonts and the MICR font: where each comes from, and which half it is in.

Usage:
    python -m checkgen.fonts fetch     download every font into data/fonts/ and verify it

Every font is fetched from its authors' own repository, pinned to a commit, or
from the author's release archive, and checked against the SHA-256 below.
The pool is split once, by hand, into a training half and an evaluation half.
Members of one superfamily (Source, Plex, Fira, Red Hat, Overpass, DejaVu)
stay in the same half, so no design is shared across the split.
"""

import functools
import hashlib
import io
import sys
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from PIL import ImageFont

from checkgen.index import REPO

FONT_DIR = REPO / "data" / "fonts"
HALVES = ("training", "evaluation")


@dataclass(frozen=True)
class Font:
    name: str
    category: str      # sans | serif | mono
    half: str          # training | evaluation
    source: str        # GitHub repo, or the archive URL
    commit: str        # pinned commit, empty for archives
    regular: str       # path inside the repo or archive
    bold: str
    license_file: str
    license: str


def _gh(name, category, half, repo, commit, regular, bold, license_file, license="OFL-1.1"):
    return Font(name, category, half, repo, commit, regular, bold, license_file, license)


DEJAVU_URL = ("https://github.com/dejavu-fonts/dejavu-fonts/releases/download/"
              "version_2_37/dejavu-fonts-ttf-2.37.tar.bz2")
DEJAVU_LICENSE = "Bitstream Vera Fonts license, with DejaVu changes in the public domain"

FONTS = [
    # ---- training half: 6 sans, 6 serif, 4 mono
    _gh("SourceSans3", "sans", "training", "adobe-fonts/source-sans",
        "87b37a2daaed80fcb8e8ccb0085c4d72ddade12e",
        "TTF/SourceSans3-Regular.ttf", "TTF/SourceSans3-Bold.ttf", "LICENSE.md"),
    _gh("SourceSerif4", "serif", "training", "adobe-fonts/source-serif",
        "80d3f8894c09c937bebfa9011247d2e1c79fd6f4",
        "TTF/SourceSerif4-Regular.ttf", "TTF/SourceSerif4-Bold.ttf", "LICENSE.md"),
    _gh("SourceCodePro", "mono", "training", "adobe-fonts/source-code-pro",
        "803b7e23ec97ae58b6232ea76519a76d428ba268",
        "TTF/SourceCodePro-Regular.ttf", "TTF/SourceCodePro-Bold.ttf", "LICENSE.md"),
    _gh("FiraSans", "sans", "training", "mozilla/Fira", "fd8c8c0a3d353cd99e8ca1662942d165e6961407",
        "ttf/FiraSans-Regular.ttf", "ttf/FiraSans-Bold.ttf", "LICENSE"),
    _gh("FiraMono", "mono", "training", "mozilla/Fira", "fd8c8c0a3d353cd99e8ca1662942d165e6961407",
        "ttf/FiraMono-Regular.ttf", "ttf/FiraMono-Bold.ttf", "LICENSE"),
    _gh("RedHatText", "sans", "training", "RedHatOfficial/RedHatFont",
        "6bb1048a6402b0076ea04f42951ec66263cd1437",
        "fonts/Proportional/RedHatText/ttf/RedHatText-Regular.ttf",
        "fonts/Proportional/RedHatText/ttf/RedHatText-Bold.ttf", "OFL.txt"),
    _gh("RedHatDisplay", "sans", "training", "RedHatOfficial/RedHatFont",
        "6bb1048a6402b0076ea04f42951ec66263cd1437",
        "fonts/Proportional/RedHatDisplay/ttf/RedHatDisplay-Regular.ttf",
        "fonts/Proportional/RedHatDisplay/ttf/RedHatDisplay-Bold.ttf", "OFL.txt"),
    _gh("RedHatMono", "mono", "training", "RedHatOfficial/RedHatFont",
        "6bb1048a6402b0076ea04f42951ec66263cd1437",
        "fonts/Mono/RedHatMono/ttf/RedHatMono-Regular.ttf",
        "fonts/Mono/RedHatMono/ttf/RedHatMono-Bold.ttf", "OFL.txt"),
    _gh("Montserrat", "sans", "training", "JulietaUla/Montserrat",
        "555facfb2a18c72c3c0380f0d9c0f060453a9058",
        "fonts/ttf/Montserrat-Regular.ttf", "fonts/ttf/Montserrat-Bold.ttf", "OFL.txt"),
    _gh("PublicSans", "sans", "training", "uswds/public-sans",
        "e40fcf567e44b4f5f08a658247663275fa1ad741",
        "fonts/ttf/PublicSans-Regular.ttf", "fonts/ttf/PublicSans-Bold.ttf", "OFL.txt"),
    _gh("EBGaramond", "serif", "training", "octaviopardo/EBGaramond12",
        "106a4a6d377987459ae5e68673a4570f13b957fb",
        "fonts/ttf/EBGaramond-Regular.ttf", "fonts/ttf/EBGaramond-Bold.ttf", "OFL.txt"),
    _gh("Merriweather", "serif", "training", "SorkinType/Merriweather",
        "4481226b336843648b5b2ee64f75737f262ded15",
        "fonts/ttf/Merriweather-Regular.ttf", "fonts/ttf/Merriweather-Bold.ttf", "OFL.txt"),
    _gh("LibreBaskerville", "serif", "training", "impallari/Libre-Baskerville",
        "9852edf75ece3af500a5ec61245f94788c3d4633",
        "fonts/ttf/LibreBaskerville-Regular.ttf", "fonts/ttf/LibreBaskerville-Bold.ttf", "OFL.txt"),
    _gh("Cinzel", "serif", "training", "NDISCOVER/Cinzel", "dd598495b0fb2ad84270d5cc75d642d2f1e8eabf",
        "fonts/ttf/Cinzel-Regular.ttf", "fonts/ttf/Cinzel-Bold.ttf", "OFL.txt"),
    _gh("Lora", "serif", "training", "cyrealtype/Lora-Cyrillic",
        "2d53b449b60e185b39f671b44fded83e0910ad30",
        "fonts/ttf/Lora-Regular.ttf", "fonts/ttf/Lora-Bold.ttf", "OFL.txt"),
    _gh("CourierPrime", "mono", "training", "quoteunquoteapps/CourierPrime",
        "7fd585a2dd4c1612c79b3308e300923d1c13df93",
        "fonts/ttf/CourierPrime-Regular.ttf", "fonts/ttf/CourierPrime-Bold.ttf", "OFL.txt"),
    # ---- evaluation half: 6 sans, 5 serif, 4 mono
    _gh("IBMPlexSans", "sans", "evaluation", "IBM/plex", "ba3013d72a8419a22c758cc51c44e04ac7ea565b",
        "packages/plex-sans/fonts/complete/ttf/IBMPlexSans-Regular.ttf",
        "packages/plex-sans/fonts/complete/ttf/IBMPlexSans-Bold.ttf", "LICENSE.txt"),
    _gh("IBMPlexSerif", "serif", "evaluation", "IBM/plex", "ba3013d72a8419a22c758cc51c44e04ac7ea565b",
        "packages/plex-serif/fonts/complete/ttf/IBMPlexSerif-Regular.ttf",
        "packages/plex-serif/fonts/complete/ttf/IBMPlexSerif-Bold.ttf", "LICENSE.txt"),
    _gh("IBMPlexMono", "mono", "evaluation", "IBM/plex", "ba3013d72a8419a22c758cc51c44e04ac7ea565b",
        "packages/plex-mono/fonts/complete/ttf/IBMPlexMono-Regular.ttf",
        "packages/plex-mono/fonts/complete/ttf/IBMPlexMono-Bold.ttf", "LICENSE.txt"),
    _gh("Overpass", "sans", "evaluation", "RedHatOfficial/Overpass",
        "c580d28bfab7f39013568e684a65eeb23eff588d",
        "fonts/ttf/Overpass-Regular.ttf", "fonts/ttf/Overpass-Bold.ttf", "OFL.txt"),
    _gh("OverpassMono", "mono", "evaluation", "RedHatOfficial/Overpass",
        "c580d28bfab7f39013568e684a65eeb23eff588d",
        "fonts/ttf_mono/OverpassMono-Regular.ttf", "fonts/ttf_mono/OverpassMono-Bold.ttf", "OFL.txt"),
    Font("DejaVuSans", "sans", "evaluation", DEJAVU_URL, "", "dejavu-fonts-ttf-2.37/ttf/DejaVuSans.ttf",
         "dejavu-fonts-ttf-2.37/ttf/DejaVuSans-Bold.ttf", "dejavu-fonts-ttf-2.37/LICENSE",
         DEJAVU_LICENSE),
    Font("DejaVuSerif", "serif", "evaluation", DEJAVU_URL, "", "dejavu-fonts-ttf-2.37/ttf/DejaVuSerif.ttf",
         "dejavu-fonts-ttf-2.37/ttf/DejaVuSerif-Bold.ttf", "dejavu-fonts-ttf-2.37/LICENSE",
         DEJAVU_LICENSE),
    Font("DejaVuSansMono", "mono", "evaluation", DEJAVU_URL, "",
         "dejavu-fonts-ttf-2.37/ttf/DejaVuSansMono.ttf", "dejavu-fonts-ttf-2.37/ttf/DejaVuSansMono-Bold.ttf",
         "dejavu-fonts-ttf-2.37/LICENSE", DEJAVU_LICENSE),
    _gh("WorkSans", "sans", "evaluation", "weiweihuanghuang/Work-Sans",
        "b35c81086186162164947bd39574683073d9b268",
        "fonts/ttf/WorkSans-Regular.ttf", "fonts/ttf/WorkSans-Bold.ttf", "OFL.txt"),
    _gh("Archivo", "sans", "evaluation", "Omnibus-Type/Archivo", "211127690e8ff106c36c935f7e5e697114cff103",
        "fonts/ttf/Archivo-Regular.ttf", "fonts/ttf/Archivo-Bold.ttf", "OFL.txt"),
    _gh("Barlow", "sans", "evaluation", "jpt/barlow", "dc2940e2e04ef4ec96c07e23e0f02aefbddd343b",
        "fonts/ttf/Barlow-Regular.ttf", "fonts/ttf/Barlow-Bold.ttf", "OFL.txt"),
    _gh("CormorantGaramond", "serif", "evaluation", "CatharsisFonts/Cormorant",
        "016784836d2ad47bc4c62b7f504a0a5875d85aeb",
        "fonts/ttf/CormorantGaramond-Regular.ttf", "fonts/ttf/CormorantGaramond-Bold.ttf", "OFL.txt"),
    _gh("CrimsonPro", "serif", "evaluation", "Fonthausen/CrimsonPro",
        "475ca6a0469ba2bd9c2a3bbf038957099392c04d",
        "fonts/ttf/CrimsonPro-Regular.ttf", "fonts/ttf/CrimsonPro-Bold.ttf", "OFL.txt"),
    _gh("Spectral", "serif", "evaluation", "productiontype/Spectral",
        "dbc06862d7030eedb1b01b60cdad8f6102f4ddfa",
        "fonts/ttf/Spectral-Regular.ttf", "fonts/ttf/Spectral-Bold.ttf", "ofl.txt"),
    _gh("JetBrainsMono", "mono", "evaluation", "JetBrains/JetBrainsMono",
        "19371302b95d218af43299bce79ddbddd0bc364d",
        "fonts/ttf/JetBrainsMono-Regular.ttf", "fonts/ttf/JetBrainsMono-Bold.ttf", "OFL.txt"),
]
BY_NAME = {f.name: f for f in FONTS}

# GnuMICR 0.30 by Eric Sandeen (GPL-2). The author's site did not answer from this
# machine; this is the author's own release archive as the Internet Archive captured
# it from sandeen.net in 2007. It is byte-identical to the github.com/alerque/gnumicr
# v0.30 copy. The Type 1 file is used: the README says the TTF was converted by a
# third party and is less accurate.
MICR_URL = ("http://web.archive.org/web/20070106015053id_/"
            "http://sandeen.net:80/GnuMICR/download/GnuMICR-0.30.tar.gz")
MICR_FILE = "GnuMICR.pfb"

# SHA-256 of every file used, keyed by its path under data/fonts/.
SHA256 = {
    "Archivo/Archivo-Bold.ttf":
        "951a0ebab63b1bb0d90a26c27625bda803d570dace3851fa2f1eea65852d8983",
    "Archivo/Archivo-Regular.ttf":
        "59fbfd8a9bb41301bfe950e7b097fd42d52af224a07761e2c1b2c959a4c9cf9a",
    "Barlow/Barlow-Bold.ttf":
        "aeb8c7772bacd65d1a89021f8874762e7747286c85ce23b396ff0c11a89525d3",
    "Barlow/Barlow-Regular.ttf":
        "1da0b65f2389aeafb817e63a18ed30569537bfa9c1d68bb45f12c25691481068",
    "Cinzel/Cinzel-Bold.ttf":
        "0c23ec565db45c5508ee95889c60ad87debd167ca07167a43a5d68572b4e2eac",
    "Cinzel/Cinzel-Regular.ttf":
        "af0031129f27dc752e8629a80b793d27abea94027faa27cc660c3fc33f607a1f",
    "CormorantGaramond/CormorantGaramond-Bold.ttf":
        "0471497b202945520720a1a92cd149cd280edef8e00c0555c27ca324ebb046dc",
    "CormorantGaramond/CormorantGaramond-Regular.ttf":
        "aba4d0a0205a57abc489db3c1c1531b4f4e59fbe5c596912be5a3b821a06efc0",
    "CourierPrime/CourierPrime-Bold.ttf":
        "ff1f38786c849d1c41fa8e447960abdb2bd75fdfb0cfcdeb524fad65a5af3638",
    "CourierPrime/CourierPrime-Regular.ttf":
        "72f793376f8e2841656bf21d77a5de010f2929bd6956a22ee848ad0c7eb978af",
    "CrimsonPro/CrimsonPro-Bold.ttf":
        "d8fc7d47b2b8681e7513e365764808b986999e1a78928cc58d04f237d8b8f798",
    "CrimsonPro/CrimsonPro-Regular.ttf":
        "c328c0eff9c9a0947d8e61efa9432ca17843863366580d4a0a16208fa0be5273",
    "DejaVuSans/DejaVuSans-Bold.ttf":
        "e6476c1b80502924294eed40894c5b18e06c181444ca953e5334262df9c27724",
    "DejaVuSans/DejaVuSans.ttf":
        "7da195a74c55bef988d0d48f9508bd5d849425c1770dba5d7bfc6ce9ed848954",
    "DejaVuSansMono/DejaVuSansMono-Bold.ttf":
        "bce60f1b4421acd9ea51ba6623d7024ecbe6817a953e3654df62a5e6bdf8f769",
    "DejaVuSansMono/DejaVuSansMono.ttf":
        "b4a6c3e4faab8773f4ff761d56451646409f29abedd68f05d38c2df667d3c582",
    "DejaVuSerif/DejaVuSerif-Bold.ttf":
        "c47b5527bcdc8dcf9ea8c77054454c5a884beaca2f44851a2a823ee639cbf07f",
    "DejaVuSerif/DejaVuSerif.ttf":
        "42d1edeb7952f31b1f96d767ed7030b08a39e0c372b0071641518864e2bffb51",
    "EBGaramond/EBGaramond-Bold.ttf":
        "0cfed122e51e3fd44ccedaef7637efed6d5bdc4ad89a6117d70241510309a186",
    "EBGaramond/EBGaramond-Regular.ttf":
        "2028dc06d3c130b4761693481436a32a8e35ed500bf58c25c53de004106125b8",
    "FiraMono/FiraMono-Bold.ttf":
        "2a28efd740e8da1da75d40ac79f0db4f60a0f1aead0b15ca16b4694a11b45fc6",
    "FiraMono/FiraMono-Regular.ttf":
        "8c86f2963208a353c3435e28ecb38a99ab68f14d7433ba00c1822cef9a9c1b44",
    "FiraSans/FiraSans-Bold.ttf":
        "12b632bf96ea4e760691f345ef7743c549ca387a018681e11094fcf6146244f1",
    "FiraSans/FiraSans-Regular.ttf":
        "a389cef71891df1232370fcebd7cfde5f74e741967070399adc91fd069b2094b",
    "IBMPlexMono/IBMPlexMono-Bold.ttf":
        "74e5eedcfa4596497d34e19023cabdabd3a8c852b903007a5654a59591a72ffb",
    "IBMPlexMono/IBMPlexMono-Regular.ttf":
        "7c6fbddca4b700be918f5f6183d9bd4464fa427fe435f0b480d77fe2bb8c5a43",
    "IBMPlexSans/IBMPlexSans-Bold.ttf":
        "22f59d358e8b9b9fb38ac6ee26a7ea7263ffa1c89a9056c101acff5add91f5d6",
    "IBMPlexSans/IBMPlexSans-Regular.ttf":
        "b47ebd72b5ce53b60f909033ff84d6fc12358cc147e2981f8c321ad3f36246b6",
    "IBMPlexSerif/IBMPlexSerif-Bold.ttf":
        "5fa66833dc80adb6252c793adb555716ec10833d2b1e5b0235b68c72cd69adf0",
    "IBMPlexSerif/IBMPlexSerif-Regular.ttf":
        "6c490ccd38e856c674e0d163f3f40742a75058b7b935998dbfbc1745ba54e474",
    "JetBrainsMono/JetBrainsMono-Bold.ttf":
        "d22c4f3821d725eb01210d278d95dfcfcaadc34699a06658d47c8a5cc5830ada",
    "JetBrainsMono/JetBrainsMono-Regular.ttf":
        "e6fd0d7e91550b3ed2b735d4312474362c4716edc4fc0577a0f61ed782d5aed1",
    "LibreBaskerville/LibreBaskerville-Bold.ttf":
        "62e23c5e6bf1e68fc0ef4ddeeab894ac21c808027f6cb6730cda2055a159ae03",
    "LibreBaskerville/LibreBaskerville-Regular.ttf":
        "df9fddf43dbd7de435c316b86a52b3d6b3ad2f6fb2ed3f6fd8bdc1835f30eec1",
    "Lora/Lora-Bold.ttf":
        "32baf740eac1bf3f257904a6cf89e4e067ca1566b375bf22f743a26fc88b3791",
    "Lora/Lora-Regular.ttf":
        "c72a925082ba55885e7b4ead25d34a3c91fa44edda72a16a3a2983fc7fa7cef3",
    "Merriweather/Merriweather-Bold.ttf":
        "a2fa4f57946c62036f79d9e8b4b642515001d65af1e6a98afc0b94bf669e3f11",
    "Merriweather/Merriweather-Regular.ttf":
        "10ec10d1f7a9b5f0eb1a964e06348ce20587d478c661ea36728cce7b57f3de1c",
    "Montserrat/Montserrat-Bold.ttf":
        "bc6e854971cea46b463be6f9eef4d9cd52f51cfc1fc0dd90c9d3e6483dc0ec61",
    "Montserrat/Montserrat-Regular.ttf":
        "3e8abe50c44c82e2242e97d1ec8c0d385c4890cdc50447bcdb8605c81a38cfb2",
    "Overpass/Overpass-Bold.ttf":
        "623f1f421fecc29095d76b3aa472c409e1b0b5db70ef2b3ba4b699546ce3d4af",
    "Overpass/Overpass-Regular.ttf":
        "bf107d7ae99031c2193cd187acc9d4e5ebd45b6ea0e6845159ce68f87eb623aa",
    "OverpassMono/OverpassMono-Bold.ttf":
        "0cd1d2134cef01a878e984e35edb2af5c3b0d674a4245cf8e167e075c85c43a7",
    "OverpassMono/OverpassMono-Regular.ttf":
        "8ae8acc4e4c0febde3dfd26a5e5ff116e3ca3eab84ca3049d3f6f24bd7ae8bbb",
    "PublicSans/PublicSans-Bold.ttf":
        "bddd96a0bcd49b292524b4beff57d770ce97482fb3f84b788959422e06b863a6",
    "PublicSans/PublicSans-Regular.ttf":
        "b577e9bc9887284e90aae5ad0699689ce36b5cd96207efbec68f77f8aed88379",
    "RedHatDisplay/RedHatDisplay-Bold.ttf":
        "bac4990e2845c796ad0cfc47c3121b09df9285858ba841f7eab8bcdea87b74f1",
    "RedHatDisplay/RedHatDisplay-Regular.ttf":
        "ab007b2a5b1590027cb049c3946de67870f6de9fa2420f8ef6e968392219aecd",
    "RedHatMono/RedHatMono-Bold.ttf":
        "c53a1dc7f143d698070c85e5893cd058ce551af5fa4002df847eec29aeb26d56",
    "RedHatMono/RedHatMono-Regular.ttf":
        "5b884e3130d8785d46c25688a5cc746613e4ce51dfdcfe9ef1e1e9236342570a",
    "RedHatText/RedHatText-Bold.ttf":
        "a44ef4b6cfefb2e90d489247cdf3e269744673ebb68b48c89ce9e37041feccb4",
    "RedHatText/RedHatText-Regular.ttf":
        "c0989952929fb6427d7b16999678418d52977aea764e66e51b76f9ca221b71b7",
    "SourceCodePro/SourceCodePro-Bold.ttf":
        "b2095e0d657e6d28dc32444a9dacabab0c9241d0bf39d96371756cc9bdbc3a5f",
    "SourceCodePro/SourceCodePro-Regular.ttf":
        "74bd80d3e42a08517cd7e1108ba3d86f2da29ac0f3065be95e0357956ab9db37",
    "SourceSans3/SourceSans3-Bold.ttf":
        "9214b9d95e4231c609802815c2646c98174e2102d0d37f88978a7f8e71006e6a",
    "SourceSans3/SourceSans3-Regular.ttf":
        "4644c81b86ec9caaa76b634889968ed3c4f4f52f054855933acc7c2b21e53b0f",
    "SourceSerif4/SourceSerif4-Bold.ttf":
        "7cf4f4e1ad74f45058d5bc61716b82560442fbdcd9d3654d2dea96bf6c683d86",
    "SourceSerif4/SourceSerif4-Regular.ttf":
        "e5a4ee6a3d87bb9024796be390c6771e2a0eb1883dae25effaf57ca01668e24b",
    "Spectral/Spectral-Bold.ttf":
        "70ddb1ec6ae3b0b8d0c79231f670de786978f19baeba2130757526e407aebf9b",
    "Spectral/Spectral-Regular.ttf":
        "c89021dc20720c8d0dcf40b0b2f6e00c13665fa8041717f581396f51b8c78f5d",
    "WorkSans/WorkSans-Bold.ttf":
        "e32ca4477095e3b259915d3db0b2acd1091e9d142706a54ba3eb2dcc54184c41",
    "WorkSans/WorkSans-Regular.ttf":
        "c4df840f74d05fddda0e716c9991f6d176bb278e43c39c8817760bbcbfdad3c5",
    "gnumicr/GnuMICR.pfb":
        "d35285bc392e9843806d103d872ebc68182adade82e18d7ab1d33836886c9c45",
    "gnumicr/GnuMICR-0.30.tar.gz":
        "4c485361e07e1eb0e09524726bf3d08a0e268dc41c6810dba49a5b45cbe432db",
}


def pool(half):
    if half not in HALVES:
        raise ValueError(f"unknown font half {half!r}")
    return [f for f in FONTS if f.half == half]


def font_path(font: Font, bold=False) -> Path:
    return FONT_DIR / font.name / Path(font.bold if bold else font.regular).name


@functools.lru_cache(maxsize=512)
def load(name: str, bold: bool, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_path(BY_NAME[name], bold)), size)


@functools.lru_cache(maxsize=64)
def load_micr(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / "gnumicr" / MICR_FILE), size)


# ------------------------------------------------------------------ fetching

def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def _check(data: bytes, want: str, what: str) -> str:
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise ValueError(f"{what}: SHA-256 {got} does not match the pinned {want}")
    return got


def fetch(out=FONT_DIR):
    """Download every font; returns {relative file: sha256}."""
    out = Path(out)
    digests, archives = {}, {}
    for f in FONTS:
        d = out / f.name
        d.mkdir(parents=True, exist_ok=True)
        if f.commit:
            files = {p: _get(f"https://raw.githubusercontent.com/{f.source}/{f.commit}/{p}")
                     for p in (f.regular, f.bold, f.license_file)}
        else:
            if f.source not in archives:
                archives[f.source] = _get(f.source)
            with tarfile.open(fileobj=io.BytesIO(archives[f.source])) as t:
                files = {p: t.extractfile(p).read() for p in (f.regular, f.bold, f.license_file)}
        for p in (f.regular, f.bold):
            key = f"{f.name}/{Path(p).name}"
            digests[key] = _check(files[p], SHA256[key], key)
        for p, data in files.items():
            (d / Path(p).name).write_bytes(data)

    data = _get(MICR_URL)
    key = "gnumicr/GnuMICR-0.30.tar.gz"
    digests[key] = _check(data, SHA256[key], key)
    d = out / "gnumicr"
    d.mkdir(parents=True, exist_ok=True)
    (d / "GnuMICR-0.30.tar.gz").write_bytes(data)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t.getmembers():
            if m.isfile():
                (d / Path(m.name).name).write_bytes(t.extractfile(m).read())
    key = f"gnumicr/{MICR_FILE}"
    digests[key] = _check((d / MICR_FILE).read_bytes(), SHA256[key], key)
    return digests


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["fetch"]:
        print(__doc__)
        return 2
    for name, digest in fetch().items():
        print(f"{digest}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Catalogue of the bundled example cases shown as a clickable gallery in the app (app/demo.py).

Every case is a 512x512 Sentinel-1 chip in app/samples/. Photo cases come with a Sentinel-2 image of the same place
(`*_optical.tif`), flood cases with a normal-day radar image (`*_normal.tif`), benchmark cases have the expert label
(`labels/*_LabelHand.tif`), and look-alike cases are no-flood
scenes the model is known to get wrong (results/tables/t11_stress.csv).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SAMPLES = Path(__file__).resolve().parent / "samples"


@dataclass(frozen=True)
class Case:
    file: str        # chip in app/samples/
    caption: str     # short gallery caption
    title: str       # heading shown with the result
    story: str       # one or two sentences: what happened / what the case is
    look_for: str    # what the viewer should notice
    kind: str        # "photo" (+ optical image), "flood" (+ normal-day image), "benchmark" (+ expert label), "lookalike"

    @property
    def path(self) -> Path:
        return SAMPLES / self.file

    @property
    def before(self) -> Path | None:
        p = SAMPLES / self.file.replace("_flood.tif", "_normal.tif")
        return p if self.kind == "flood" and p.exists() else None

    @property
    def optical(self) -> Path | None:
        p = SAMPLES / self.file.replace("_flood.tif", "_optical.tif")
        return p if self.file.endswith("_flood.tif") and p.exists() else None

    @property
    def label(self) -> Path | None:
        p = SAMPLES / "labels" / self.file.replace("_S1Hand.tif", "_LabelHand.tif")
        return p if self.kind == "benchmark" and p.exists() else None


GROUPS = [  # kind, heading, one-line explanation (order of the galleries in the app)
    ("photo", "Radar + satellite photo", "New floods. The photo is used where the sky is clear, radar under cloud."),
    ("flood", "Radar only: before and after", "Radar models never trained on these. Orange is new flooding."),
    ("benchmark", "Checked by experts", "Compare the model's map with the experts' map."),
    ("lookalike", "Known failures", "No flood here, but the radar signal looks like water."),
]
_FLOOD = "Choose *Normal day* above the picture to see the place before the flood."
_PHOTO = "Choose *Satellite photo* above the picture to see where clouds hide the ground; radar maps those parts."
_BENCH = "Choose *Experts' map* above the picture to compare the two maps."

CASES: list[Case] = [
    Case("new_rufiji_2024_flood.tif", "Rufiji 2024", "Rufiji, Tanzania: river delta flood (13 May 2024)",
         "Radar image of 13 May 2024 with a satellite photo of 14 May 2024. No model was trained on this flood.",
         _PHOTO, "photo"),
    Case("new_trinidad_2025_flood.tif", "Beni 2025", "Trinidad, Bolivia: savanna flood (16 Apr 2025)",
         "Radar image and satellite photo of the same day, 16 Apr 2025. No model was trained on this flood.",
         _PHOTO, "photo"),
    Case("new_kosi_2024_flood.tif", "Kosi 2024", "Kosi, Bihar, India: river flood (9 Oct 2024)",
         "A hard case. Radar image of 9 Oct 2024 with a hazy satellite photo of 8 Oct 2024. No model was trained on this "
         "flood.",
         "**The app finds almost no water here.** A simple water index calls 43 % of the clear area water, but haze can "
         "cause that, and neither image shows open water. Nobody has checked this place by hand.", "photo"),
    Case("new_valencia_2024_flood.tif", "Valencia 2024", "Valencia, Spain: flash flood (1 Nov 2024)",
         "Flash flood after the storm of 29 October 2024. Radar image of 1 Nov 2024, compared with a normal day "
         "(26 Oct 2023).", _FLOOD, "flood"),
    Case("new_porto_alegre_2024_flood.tif", "Porto Alegre 2024",
         "Porto Alegre, Brazil: river flood (11 May 2024)",
         "Rio Grande do Sul floods of May 2024. Radar image of 11 May 2024, compared with 12 May 2025.",
         _FLOOD, "flood"),
    Case("new_pakistan_sindh_2022_flood.tif", "Sindh 2022",
         "Dadu, Sindh, Pakistan: monsoon flood (8 Sep 2022)",
         "Pakistan's 2022 monsoon floods. Radar image of 8 Sep 2022, compared with 15 Sep 2023.", _FLOOD, "flood"),
    Case("new_kakhovka_2023_flood.tif", "Kherson 2023", "Kherson, Ukraine: dam-breach flood (13 Jun 2023)",
         "Flooding along the Dnipro after the Kakhovka dam breach of 6 June 2023. Radar image of 13 Jun 2023, "
         "compared with 1 Jun 2023.", _FLOOD, "flood"),
    Case("new_sylhet_2022_flood.tif", "Sylhet 2022",
         "Sylhet, Bangladesh: monsoon flood under cloud (18 Jun 2022)",
         "During this flood the optical satellite saw only cloud, so an optical model could not map it. Radar "
         "sees through cloud. Compared with 25 Jun 2023.", _FLOOD, "flood"),
    Case("Bolivia_314919_S1Hand.tif", "Bolivia", "Bolivia: flood event held out from training",
         "This whole flood event was kept out of training to test the model on a new place. Experts drew the true "
         "water.", _BENCH, "benchmark"),
    Case("India_900498_S1Hand.tif", "India", "India: benchmark image",
         "Benchmark image from Sen1Floods11. Experts drew the true water.", _BENCH, "benchmark"),
    Case("Paraguay_790830_S1Hand.tif", "Paraguay", "Paraguay: benchmark image",
         "Benchmark image from Sen1Floods11. Experts drew the true water.", _BENCH, "benchmark"),
    Case("USA_430764_S1Hand.tif", "USA", "USA: benchmark image",
         "Benchmark image from Sen1Floods11. Experts drew the true water.", _BENCH, "benchmark"),
    Case("Spain_7370579_S1Hand.tif", "Spain", "Spain: benchmark image",
         "Benchmark image from Sen1Floods11. Experts drew the true water.", _BENCH, "benchmark"),
    Case("stress_sahara_dunes.tif", "Sahara dunes", "Grand Erg Oriental, Algeria: dry sand, no water",
         "A desert with no water at all (9 Jan 2024). Dry sand returns as little radar signal as calm water, and the "
         "training data has no deserts.",
         "**The model gets this wrong:** it paints the dunes as water. An image of a normal day would show the same "
         "'water', so none of it would count as new flooding.",
         "lookalike"),
    Case("stress_alps_snow.tif", "Alps snow", "Aletsch, Swiss Alps: melting snow, no flood",
         "Glaciers and melting snow on 22 May 2024. Wet snow also looks like calm water to radar.",
         "**The model gets this partly wrong:** some snow fields are mapped as water. Purple marks where it is unsure.",
         "lookalike"),
]

NAMES = {c.file: c.title for c in CASES}  # file -> plain label (used by scripts/31_build_demo.py)

"""Point d'entree : python main.py   (ou python main.py --cli)"""
import sys
from pathlib import Path

from data.generate_data import generate
from pipeline.trainer import train_with_builder
from app.api import ClinicalAPI
from app.interface_clinique import run_cli

CSV = Path(__file__).parent / "data" / "patient_data.csv"

MODELES = {"Regression logistique": "logistic_regression",
           "Reseau de neurones": "neural_network"}


def main():
    if not CSV.exists():
        generate(CSV)

    systems = {}
    for nom, model_type in MODELES.items():
        # le pipeline est construit etape par etape par le Builder
        system = train_with_builder(CSV, model_type, lr=0.1, epochs=1500)
        res = system.evaluate()
        print(f"{nom:22s}", {k: round(v, 3) for k, v in res.items()})
        systems[nom] = system

    patient = {"age": 45, "temperature": 39.2, "toux": 1,
               "fatigue": 1, "saturation_o2": 91.0}
    print("\nPatient test :", patient)
    for nom, s in systems.items():
        print(f"  {nom:22s} -> {s.diagnose(patient)}")

    api_predictor = systems["Regression logistique"].predictor
    print("\nAPI :", ClinicalAPI(api_predictor).post_diagnose(patient))

    if "--cli" in sys.argv:
        run_cli(api_predictor)


if __name__ == "__main__":
    main()
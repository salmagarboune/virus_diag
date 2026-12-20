"""
Design Pattern BUILDER applique a la construction du pipeline IA.

- VirusDiagnosisSystem  : le PRODUIT final (objet complexe assemble etape par etape)
- VirusModelBuilder     : le BUILDER (construit le produit piece par piece)
- VirusPipelineDirector : (optionnel) le DIRECTOR qui impose l'ordre de construction
"""
from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from core.optimizer import GradientDescent
from utils.preprocessing import Standardizer
from pipeline.trainer import Trainer
from pipeline.evaluator import Evaluator
from pipeline.predictor import ClinicalPredictor


# ----------------------------------------------------------------------
# 2. OBJET FINAL (Product)
# ----------------------------------------------------------------------
class VirusDiagnosisSystem:
    """Systeme de diagnostic complet : donnees, pretraitement, modele,
    optimiseur, trainer, evaluator et predictor."""

    def __init__(self):
        # configuration
        self.csv_path = None
        self.model_type = None
        self.lr = 0.1
        self.epochs = 1500
        self.hidden = 8
        # composants
        self.dataset = None
        self.scaler = None
        self.model = None
        self.optimizer = None
        self.trainer = None
        self.evaluator = None
        self.predictor = None
        # donnees (train / test)
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.X_train_s = self.X_test_s = None
        self.is_trained = False

    def train(self):
        """Entraine le modele sur les donnees d'entrainement normalisees."""
        self.trainer.train(self.model, self.X_train_s, self.y_train)
        self.is_trained = True
        return self

    def evaluate(self):
        """Evalue le modele sur le jeu de test normalise."""
        self._check_trained()
        return self.evaluator.evaluate(self.model, self.X_test_s, self.y_test)

    def diagnose(self, patient_data):
        """Diagnostique un patient : 'Infecte' ou 'Sain'."""
        self._check_trained()
        return self.predictor.diagnose(patient_data)

    def _check_trained(self):
        if not self.is_trained:
            raise ValueError("Le systeme doit etre entraine (train()) avant cette operation")


# ----------------------------------------------------------------------
# 1 & 3. BUILDER
# ----------------------------------------------------------------------
class VirusModelBuilder:
    """
    Construit etape par etape un VirusDiagnosisSystem.

    Ordre : set_config -> build_dataset -> build_preprocessor -> build_model
            -> build_optimizer -> build_trainer -> build_evaluator
            -> build_predictor -> get_result
    """

    SUPPORTED_MODELS = ("logistic_regression", "neural_network")

    def __init__(self):
        self.reset()

    def reset(self):
        self._system = VirusDiagnosisSystem()
        return self

    def set_config(self, csv_path, model_type="logistic_regression",
                   lr=0.1, epochs=1500, hidden=8):
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(f"Type de modele '{model_type}' non supporte")
        s = self._system
        s.csv_path, s.model_type = csv_path, model_type
        s.lr, s.epochs, s.hidden = lr, epochs, hidden
        return self

    def build_dataset(self):
        s = self._system
        if s.csv_path is None:
            raise ValueError("Appelez set_config() avant build_dataset()")
        s.dataset = Dataset(s.csv_path).load()
        s.X_train, s.X_test, s.y_train, s.y_test = s.dataset.split()
        return self

    def build_preprocessor(self):
        s = self._system
        if s.X_train is None:
            raise ValueError("build_dataset() doit preceder build_preprocessor()")
        s.scaler = Standardizer().fit(s.X_train)
        s.X_train_s = s.scaler.transform(s.X_train)
        s.X_test_s = s.scaler.transform(s.X_test)
        return self

    def build_model(self):
        s = self._system
        if s.X_train is None:
            raise ValueError("build_dataset() doit preceder build_model()")
        n_features = s.X_train.shape[1]
        if s.model_type == "logistic_regression":
            s.model = LogisticRegression(n_features)
        else:
            s.model = NeuralNetwork(n_features, hidden=s.hidden)
        return self

    def build_optimizer(self):
        self._system.optimizer = GradientDescent(lr=self._system.lr)
        return self

    def build_trainer(self):
        s = self._system
        if s.optimizer is None:
            raise ValueError("build_optimizer() doit preceder build_trainer()")
        s.trainer = Trainer(s.optimizer, epochs=s.epochs)
        return self

    def build_evaluator(self):
        self._system.evaluator = Evaluator()
        return self

    def build_predictor(self):
        s = self._system
        if s.model is None or s.scaler is None:
            raise ValueError("build_model() et build_preprocessor() doivent preceder build_predictor()")
        s.predictor = ClinicalPredictor(s.model, s.scaler, s.dataset.feature_names)
        return self

    def get_result(self):
        s = self._system
        parts = {"dataset": s.dataset, "scaler": s.scaler, "model": s.model,
                 "optimizer": s.optimizer, "trainer": s.trainer,
                 "evaluator": s.evaluator, "predictor": s.predictor}
        missing = [name for name, part in parts.items() if part is None]
        if missing:
            raise ValueError("Construction incomplete, composants manquants : " + ", ".join(missing))
        self.reset()
        return s


# ----------------------------------------------------------------------
# Director (optionnel) : encapsule l'ordre de construction
# ----------------------------------------------------------------------
class VirusPipelineDirector:
    def __init__(self, builder=None):
        self.builder = builder or VirusModelBuilder()

    def build_full_system(self, csv_path, model_type="logistic_regression",
                          lr=0.1, epochs=1500, hidden=8):
        return (self.builder
                .set_config(csv_path, model_type, lr, epochs, hidden)
                .build_dataset()
                .build_preprocessor()
                .build_model()
                .build_optimizer()
                .build_trainer()
                .build_evaluator()
                .build_predictor()
                .get_result())
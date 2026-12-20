"""Entrainement des modeles + construction du pipeline via le Builder."""


class Trainer:
    """Boucle d'entrainement : applique l'optimiseur sur les gradients du modele."""

    def __init__(self, optimizer, epochs=1000):
        self.optimizer = optimizer
        self.epochs = epochs

    def train(self, model, X, y):
        for _ in range(self.epochs):
            self.optimizer.step(model.params, model.gradients(X, y))
        return model


def train_with_builder(csv_path, model_type="logistic_regression",
                       lr=0.1, epochs=1500, hidden=8):
    """Construit le pipeline complet avec le Builder, puis l'entraine."""
    # import local pour eviter une importation circulaire (builder importe Trainer)
    from pipeline.builder import VirusModelBuilder

    system = (VirusModelBuilder()
              .set_config(csv_path, model_type, lr, epochs, hidden)
              .build_dataset()
              .build_preprocessor()
              .build_model()
              .build_optimizer()
              .build_trainer()
              .build_evaluator()
              .build_predictor()
              .get_result())
    return system.train()
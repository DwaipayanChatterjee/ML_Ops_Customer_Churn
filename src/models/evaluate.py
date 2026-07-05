from abc import ABC, abstractmethod
from sklearn.metrics import classification_report, confusion_matrix


class BaseModelEvaluator(ABC):
    """
    Abstract base class for model evaluation.
    """

    @abstractmethod
    def evaluate(self, model, X_test, y_test) -> None:
        """
        Evaluate the trained model.

        Args:
            model: Trained machine learning model.
            X_test: Test feature set.
            y_test: Test target labels.
        """
        pass


class ClassificationModelEvaluator(BaseModelEvaluator):
    """
    Concrete implementation for evaluating classification models.
    """

    def evaluate(self, model, X_test, y_test) -> None:
        """
        Evaluate the model using classification metrics.
        """

        predictions = model.predict(X_test)

        print("Classification Report")
        print(classification_report(y_test, predictions))

        print("Confusion Matrix")
        print(confusion_matrix(y_test, predictions))
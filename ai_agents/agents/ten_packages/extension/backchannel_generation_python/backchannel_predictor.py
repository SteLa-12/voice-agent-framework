
from pathlib import Path
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
from openai import AsyncOpenAI

from .backchannel_type import BackchannelType


class BackchannelPredictor:
    def __init__(self, ten_logger, openai_api_key: str, multiclass: bool = False):
        """Backchannel prediction class, trying to predict the specific type of backchannel.
        Including two different modes in the backchannel prediction:
        - Multiclass: This mode tries to predict the type of backchannel (from [BackchanneType] class) directly with a small transformer model (DistilBERT)
        - Binary: This mode first identifies whether the type of backchannel is either an assessment or a continuer.
        Depending on the result, it either randomly selects on of the continuer backchannels or uses a fast and efficient LLM (gpt-4o-mini) to select the correct assessment backchannel type from the [BackchanneType] class.

        Args:
            ten_logger (_type_): Logging object created by the ten environment, used to log important information about the backchannel generation
            openai_api_key (str): OpenAI API key needed to predict the type of assessment backchannel
            multiclass (bool, optional): Selection of the mode. Defaults to False (which means a binary approach is taken).

        Raises:
            FileNotFoundError: Thrown when the prediction-model is not found in the system
        """

        # Variable defines whether to use the normal backchannel class prediction (assessment vs. continuer) or the original multi-class backchannel type prediction
        self.multiclass = multiclass
        self.ten_logger = ten_logger
        self.openai_api_key = openai_api_key

        # Load backchannel prediction model and tokenizer
        # Load model and tokenizer from local folder
        if self.multiclass:
            # Select different modelclass
            model_dir = Path(__file__).resolve().parent / "prediction-model-multiclass"
        else:
            model_dir = Path(__file__).resolve().parent / "prediction-model"
        # model_dir = Path("ten_packages/extension/backchannel_generation_python/prediction-model")
        if not model_dir.exists():
            raise FileNotFoundError(f"Model folder not found: {model_dir.resolve()}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.ten_logger.log_info(
            f"BackchannelPredictor initialized (multiclass={self.multiclass}, device={self.device}, model_dir={model_dir})"
        )

    def _retrieve_prediction(self, utterance: str) -> tuple[str, np.ndarray]:
        """Helper function which calculates the expected output from the transformer model (either multiclass or binary)

        Args:
            utterance (str): Spoken text on which the classification should be performed.

        Returns:
            tuple[str, np.ndarray]: The label holding the predicted class and a numpy array holding the probabilities for the predicted class
        """
        
        encoding = self.tokenizer(
            utterance,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        )
        encoding = {k: v.to(self.device) for k, v in encoding.items()}

        with torch.no_grad():
            logits = self.model(**encoding).logits
            probs = torch.softmax(logits, dim=-1).squeeze(0)

        pred_idx = int(torch.argmax(probs).item())
        id2label = self.model.config.id2label or {}
        predicted_label = id2label.get(
            str(pred_idx), id2label.get(pred_idx, f"LABEL_{pred_idx}")
        )
        return predicted_label, probs.cpu().numpy()

        # Simple testing procedure
        # if np.random.rand() < 0.5:
        #     return "assessment", np.array([0.5])  # Simulate assessment prediction
        # return "continuer", np.array([0.5])  # Simulate continuer prediction
    
    def _predict_assessment_backchannel(self, utterance: str) -> BackchannelType:
        """Does a request to OpenAI to select correct backchanneltype from BackchannelType.get_assessments() based on the utterance.

        Args:
            utterance (str): Spoken text, used as input for the backchannel prediction model to determine the correct backchannel type

        Returns:
            BackchannelType: Predicted backchannel type that is selected from the assessment backchannel types
        """

        self.ten_logger.log_debug(
            f"Starting assessment backchannel prediction for utterance: '{utterance}'"
        )

        allowed_values = [bc_type.value for bc_type in BackchannelType.get_assessments()]

        if not self.openai_api_key:
            self.ten_logger.log_warn(
                "OPENAI_API_KEY is missing; using random assessment backchannel fallback"
            )
            return np.random.choice(BackchannelType.get_assessments())

        client = AsyncOpenAI(api_key=self.openai_api_key)

        try:
            self.ten_logger.log_debug(
                f"Starting OpenAI assessment prediction for utterance length={len(utterance)}"
            )
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0,
                max_tokens=8,
                messages=[
                    {"role": "system", "content": ""},
                    {
                        "role": "user",
                        "content": (
                            "Choose the best assessment backchannel type for this utterance. "
                            f"Utterance: {utterance}\n"
                            f"Allowed values: {', '.join(allowed_values)}"
                        ),
                    },
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "backchannel_selection",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "backchannel_type": {
                                    "type": "string",
                                    "enum": allowed_values,
                                }
                            },
                            "required": ["backchannel_type"],
                            "additionalProperties": False,
                        },
                    },
                },
            )

            content = response.choices[0].message.content or "{}"
            selected_type = json.loads(content).get("backchannel_type", "").strip()

            if selected_type not in allowed_values:
                self.ten_logger.log_warn(
                    f"OpenAI returned invalid assessment backchannel '{selected_type}'; falling back to random"
                )
                return np.random.choice(BackchannelType.get_assessments())

            self.ten_logger.log_debug(
                f"OpenAI assessment prediction selected '{selected_type}'"
            )
            return BackchannelType.type_from_string(selected_type)
        except Exception as exc:
            self.ten_logger.log_warn(
                f"OpenAI assessment prediction failed ({exc}); using random assessment fallback"
            )
            return np.random.choice(BackchannelType.get_assessments())
    
    def _predict_backchannel_binary(self, utterance: str) -> tuple[BackchannelType, np.ndarray]:
        """Binary prediction procedure:
        1. predict the type of backchannel: assessment or continuer
        2. if continuer: random backchannel reproduced
        3. else: call to gpt-4o-mini for backchannel assessment type prediction

        Args:
            utterance (str): Sentence on which the backchannel prediction needs to be performed

        Returns:
            tuple[BackchannelType, np.ndarray]: BackchannelType and the probability of the predicted type.
        """
        predicted_label, probs = self._retrieve_prediction(utterance)
        normalized_label = predicted_label.strip().lower()
        self.ten_logger.log_debug(
            f"Local binary backchannel classifier predicted label='{normalized_label}'"
        )

        if normalized_label == "assessment":
            return self._predict_assessment_backchannel(utterance), probs

        return np.random.choice(BackchannelType.get_continuers()), probs
    
    def _predict_backchannel_multiclass(self, utterance: str) -> tuple[BackchannelType, np.ndarray]:
        """Multiclass prediction procedure

        Args:
            utterance (str): Sentence on which the backchannel prediction needs to be performed

        Returns:
            tuple[BackchannelType, np.ndarray]: BackchannelType and the probability of the predicted type.
        """
        predicted_label, probs = self._retrieve_prediction(utterance)
        return BackchannelType.type_from_string(predicted_label), probs

    def predict(self, utterance: str) -> tuple[BackchannelType, np.ndarray]:
        """General procedure for backchannel prediction
        Depending on the selected mode, another type of prediction mode will be used.

        Args:
            utterance (str): Sentence on which the backchannel prediction needs to be performed

        Returns:
            tuple[BackchannelType, np.ndarray]: BackchannelType and the probability of the predicted type.
        """
        if self.multiclass:
            return self._predict_backchannel_multiclass(utterance)
        else:
            return self._predict_backchannel_binary(utterance)
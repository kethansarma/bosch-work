import boto3
import joblib
import pandas as pd
import tempfile
import xgboost as xgb
import logging
from typing import Dict, Optional, Tuple, List
from config import ModelConfig

logger = logging.getLogger(__name__)


class S3ModelManager:
    """
    Universal S3 Model Manager that handles multiple model formats:
    - XGBoost native binary format (.sav, .model, .json)
    - Joblib serialized models (.sav, .pkl)
    - Automatically extracts features from training data files
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.s3 = boto3.client("s3")
        logger.info(f"Initialized S3ModelManager for bucket: {config.s3_bucket}")

    def load_latest_models(
        self,
    ) -> Tuple[Dict[int, xgb.XGBClassifier], Dict[int, List[str]]]:
        """
        Get models and features from latest valid timestamp folder

        Returns:
            Tuple of (models_dict, features_dict) where:
            - models_dict: {horizon: XGBClassifier}
            - features_dict: {horizon: [feature_names]}
        """
        timestamp = self._get_latest_valid_timestamp()
        if not timestamp:
            raise ValueError("No valid model timestamp found in S3")

        logger.info(f"Loading latest models from timestamp: {timestamp}")
        return self._load_models_and_features(timestamp)

    def load_models_from_timestamp(
        self, timestamp: str
    ) -> Tuple[Dict[int, xgb.XGBClassifier], Dict[int, List[str]]]:
        """
        Load models and features from specific timestamp folder

        Args:
            timestamp: Specific timestamp folder to load from

        Returns:
            Tuple of (models_dict, features_dict)
        """
        if not self._validate_timestamp_folder(timestamp):
            raise ValueError(f"Invalid or incomplete models in timestamp: {timestamp}")

        logger.info(f"Loading models from specified timestamp: {timestamp}")
        return self._load_models_and_features(timestamp)

    def _get_latest_valid_timestamp(self) -> Optional[str]:
        """
        Get most recent timestamp with all required models and training data

        Returns:
            Latest valid timestamp string or None if no valid folder found
        """
        try:
            response = self.s3.list_objects_v2(
                Bucket=self.config.s3_bucket,
                Prefix=f"{self.config.models_base_path}/",
                Delimiter="/",
            )

            if "CommonPrefixes" not in response:
                logger.warning("No timestamp folders found in S3")
                return None

            # Get all timestamps sorted in descending order (newest first)
            timestamps = sorted(
                [
                    prefix["Prefix"].rstrip("/").split("/")[-1]
                    for prefix in response["CommonPrefixes"]
                ],
                reverse=True,
            )

            logger.info(
                f"Found {len(timestamps)} timestamp folders: {timestamps[:3]}..."
            )

            # Return first timestamp that has all required files
            for timestamp in timestamps[1:]:
                if self._validate_timestamp_folder(timestamp):
                    logger.info(f"Selected valid timestamp: {timestamp}")
                    return timestamp
                else:
                    logger.warning(f"Timestamp {timestamp} is incomplete, skipping")

            logger.error("No valid timestamp folders found")
            return None

        except Exception as e:
            logger.error(f"Error getting latest timestamp: {e}")
            return None

    def _validate_timestamp_folder(self, timestamp: str) -> bool:
        """
        Check if all required model files and training data files exist

        Args:
            timestamp: Timestamp folder to validate

        Returns:
            True if all required files are present, False otherwise
        """
        try:
            prefix = f"{self.config.models_base_path}/{timestamp}/"
            response = self.s3.list_objects_v2(
                Bucket=self.config.s3_bucket, Prefix=prefix
            )

            if "Contents" not in response:
                logger.warning(f"No files found in timestamp folder: {timestamp}")
                return False

            # Get list of files in the folder
            files = [obj["Key"].split("/")[-1] for obj in response["Contents"]]
            logger.debug(f"Files in {timestamp}: {files}")

            # Check if all horizon models exist
            required_model_files = [
                self.config.get_model_filename(horizon)
                for horizon in self.config.horizons
            ]

            # Check if all training data files exist
            required_data_files = [
                self.config.get_training_data_filename(horizon)
                for horizon in self.config.horizons
            ]

            required_files = required_model_files + required_data_files

            missing_files = [f for f in required_files if f not in files]

            if missing_files:
                logger.warning(f"Missing files in {timestamp}: {missing_files}")
                return False

            logger.debug(f"Timestamp {timestamp} has all required files")
            return True

        except Exception as e:
            logger.error(f"Error validating timestamp {timestamp}: {e}")
            return False

    def _detect_model_format(self, file_path: str) -> str:
        """
        Detect the format of a model file by reading its header

        Args:
            file_path: Path to the model file

        Returns:
            'joblib' or 'xgboost' format identifier
        """
        try:
            with open(file_path, "rb") as f:
                header = f.read(50)  # Read more bytes for better detection

            # Joblib/pickle signatures
            if (
                header.startswith(b"\x80")  # Pickle protocol
                or b"joblib" in header
                or b"sklearn" in header
                or b"xgboost.sklearn" in header
            ):
                return "joblib"

            # XGBoost native format typically starts with different patterns
            # Could be binary format or JSON
            return "xgboost"

        except Exception as e:
            logger.warning(f"Error detecting format for {file_path}: {e}")
            return "xgboost"  # Default fallback

    def _load_single_model(self, model_key: str, horizon: int) -> xgb.XGBClassifier:
        """
        Load a single model with automatic format detection

        Args:
            model_key: S3 key for the model file
            horizon: Horizon value for logging

        Returns:
            Loaded XGBClassifier model
        """
        with tempfile.NamedTemporaryFile() as tmp:
            try:
                # Download model file
                logger.debug(f"Downloading model: {model_key}")
                self.s3.download_file(self.config.s3_bucket, model_key, tmp.name)

                # Detect format
                format_type = self._detect_model_format(tmp.name)
                logger.info(f"Detected {format_type} format for horizon {horizon}")

                # Load based on detected format
                if format_type == "joblib":
                    model = joblib.load(tmp.name)
                    logger.info(f"Loaded joblib model for horizon {horizon}")
                else:
                    model = xgb.XGBClassifier()
                    model.load_model(tmp.name)
                    logger.info(f"Loaded XGBoost native model for horizon {horizon}")

                # Verify it's an XGBClassifier
                if not isinstance(model, xgb.XGBClassifier):
                    raise ValueError(
                        f"Loaded object is not XGBClassifier: {type(model)}"
                    )

                return model

            except Exception as e:
                logger.error(f"Failed to load model for horizon {horizon}: {e}")
                raise

    def _load_single_training_data(self, data_key: str, horizon: int) -> List[str]:
        """
        Load training data and extract feature names

        Args:
            data_key: S3 key for the training data file
            horizon: Horizon value for logging

        Returns:
            List of feature column names
        """
        with tempfile.NamedTemporaryFile() as tmp:
            try:
                # Download training data
                logger.debug(f"Downloading training data: {data_key}")
                self.s3.download_file(self.config.s3_bucket, data_key, tmp.name)

                # Load parquet file
                train_data = pd.read_parquet(tmp.name)
                feature_names = train_data.columns.tolist()

                logger.info(
                    f"Extracted {len(feature_names)} features for horizon {horizon}"
                )
                logger.debug(
                    f"Sample features for horizon {horizon}: {feature_names[:5]}..."
                )

                return feature_names

            except Exception as e:
                logger.error(f"Failed to load training data for horizon {horizon}: {e}")
                raise

    def _load_models_and_features(
        self, timestamp: str
    ) -> Tuple[Dict[int, xgb.XGBClassifier], Dict[int, List[str]]]:
        """
        Load both models and extract features from training data for all horizons

        Args:
            timestamp: Timestamp folder to load from

        Returns:
            Tuple of (models_dict, features_dict)
        """
        models = {}
        features = {}

        logger.info(
            f"Loading models and features for {len(self.config.horizons)} horizons"
        )

        for horizon in self.config.horizons:
            try:
                # Load model
                model_key = (
                    f"{self.config.models_base_path}/{timestamp}/"
                    f"{self.config.get_model_filename(horizon)}"
                )
                models[horizon] = self._load_single_model(model_key, horizon)

                # Load training data for features
                data_key = (
                    f"{self.config.models_base_path}/{timestamp}/"
                    f"{self.config.get_training_data_filename(horizon)}"
                )
                features[horizon] = self._load_single_training_data(data_key, horizon)

                logger.info(
                    f"✅ Successfully loaded model and features for horizon {horizon}"
                )

            except Exception as e:
                logger.error(f"❌ Failed to load horizon {horizon}: {e}")
                raise

        # Log summary
        logger.info(f"Successfully loaded all models and features:")
        for horizon in models.keys():
            logger.info(
                f"  Horizon {horizon}: {type(models[horizon]).__name__} with {len(features[horizon])} features"
            )

        return models, features

    def list_available_timestamps(self) -> List[str]:
        """
        Get list of all available timestamp folders

        Returns:
            List of timestamp strings, sorted newest first
        """
        try:
            response = self.s3.list_objects_v2(
                Bucket=self.config.s3_bucket,
                Prefix=f"{self.config.models_base_path}/",
                Delimiter="/",
            )

            if "CommonPrefixes" not in response:
                return []

            timestamps = sorted(
                [
                    prefix["Prefix"].rstrip("/").split("/")[-1]
                    for prefix in response["CommonPrefixes"]
                ],
                reverse=True,
            )

            return timestamps

        except Exception as e:
            logger.error(f"Error listing timestamps: {e}")
            return []

    def get_timestamp_info(self, timestamp: str) -> Dict:
        """
        Get detailed information about a specific timestamp folder

        Args:
            timestamp: Timestamp to inspect

        Returns:
            Dictionary with folder information
        """
        try:
            prefix = f"{self.config.models_base_path}/{timestamp}/"
            response = self.s3.list_objects_v2(
                Bucket=self.config.s3_bucket, Prefix=prefix
            )

            if "Contents" not in response:
                return {"valid": False, "files": [], "error": "No files found"}

            files = []
            for obj in response["Contents"]:
                filename = obj["Key"].split("/")[-1]
                size_mb = obj["Size"] / (1024 * 1024)
                files.append(
                    {
                        "name": filename,
                        "size_mb": round(size_mb, 2),
                        "last_modified": obj["LastModified"],
                    }
                )

            is_valid = self._validate_timestamp_folder(timestamp)

            return {
                "timestamp": timestamp,
                "valid": is_valid,
                "file_count": len(files),
                "files": files,
                "horizons": self.config.horizons,
                "expected_model_files": [
                    self.config.get_model_filename(h) for h in self.config.horizons
                ],
                "expected_data_files": [
                    self.config.get_training_data_filename(h)
                    for h in self.config.horizons
                ],
            }

        except Exception as e:
            logger.error(f"Error getting timestamp info: {e}")
            return {"valid": False, "error": str(e)}
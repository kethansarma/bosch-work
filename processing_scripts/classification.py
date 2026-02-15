import logging
from src import ClassificationProcessor
from config import DataConfig
from datetime import datetime
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger(__name__)
if __name__ == "__main__":
    # Setup snowflake connection
    data_config = DataConfig()
    processor = ClassificationProcessor(data_config)
    try:
        # Run classification with default parameters
        final_result = processor.process_classification(temperature=0, batch_size=10)
        # final_df['created_at'] = datetime.now().strftime("%Y-%m-%d")
        # processor.snowflake.write_to_snowflake(final_df, processor.data_config.classification_account_table)
    except Exception as e:
        logger.error(f"Classification processing failed: {str(e)}", exc_info=True)
        raise
    finally:
        # Close connection when done
        processor.snowflake.close()
from unittest import TestCase
from unittest.mock import Mock, call

from flux3.pipeline import Pipeline


class OffloadTests(TestCase):
    def test_offload_previous_model_before_loading_next(self):
        pipeline = Pipeline.__new__(Pipeline)
        pipeline.device = "cuda"
        pipeline.offload = True
        models = Mock()
        pipeline.dits = {"base": models.base, "distilled": models.distilled}

        pipeline.dit("distilled")
        models.reset_mock()
        self.assertIs(pipeline.dit("base"), models.base)
        self.assertEqual(models.mock_calls, [call.distilled.to("cpu"), call.base.to("cuda")])

from kedro.pipeline import Node, Pipeline
from .nodes import select_features, scale_features
from ..data_science.nodes import split_data
def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(func=split_data,inputs=["model_input_table", "params:model_options"],outputs=["fe_X_train", "fe_X_test", "fe_y_train", "fe_y_test"],name="fe_split_data_node",),
            Node(func=select_features,inputs=["fe_X_train", "params:model_options"],outputs="selected_X_train",name="select_train_features_node",),
            Node(func=select_features,inputs=["fe_X_test", "params:model_options"],outputs="selected_X_test",name="select_test_features_node",),
            Node(func=scale_features,inputs=["selected_X_train", "selected_X_test"],outputs=["X_train_scaled", "X_test_scaled"],name="scale_features_node",),
        ],
        tags="fe")
# Failure-Case Gallery

Add representative images after running inference. Each case should explain why the detector failed and what experiment was designed to test the issue.

Recommended examples:

| Case | Image | Failure Type | Explanation | Follow-up Experiment |
| --- | --- | --- | --- | --- |
| 1 | TBD | Heavy occlusion | Multiple pedestrians overlap in dense regions. | Higher resolution and sliced inference |
| 2 | TBD | Far-field small pedestrian | Targets occupy very few pixels. | 1280 px training/evaluation |
| 3 | TBD | False positive | Background structure resembles a person. | Confidence threshold and error review |

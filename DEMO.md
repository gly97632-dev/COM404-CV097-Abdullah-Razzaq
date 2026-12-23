# Five-minute demonstration guide

1. Explain the task: reduce binary 16 x 16 digits from 256 features to 2 or 9.
2. Show the data source and the stratified split. Training = 1,115; testing = 478.
3. Run `python compare_projections.py`. PCA finds directions of high variance; LDA uses training labels to favor class separation.
4. Show the four accuracies and the three scatter plots. LDA-2 improves on PCA-2 but the nine-dimensional variants perform much better.
5. Explain Fisher J: the first LDA coordinate has between-class scatter 7.636 times its within-class scatter on training data. t-SNE is a visualization only.
6. Discuss a single split, fixed k, and no writer-level grouping. State the AI assistance and explain each function in your own words.

## Questions for revision
- Why fit the projection only on training data? To avoid information leakage.
- Why can LDA have at most nine directions? There are ten classes, and the between-class scatter has rank at most C - 1.
- Why use the same k and same test set? To isolate the effect of the representation.
- Why no t-SNE accuracy? The plot uses test points solely for visualization, not a learned classifier.
- Why does a high Fisher criterion not ensure perfect classification? One direction cannot eliminate all class overlap.

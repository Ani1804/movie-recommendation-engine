# Exploratory analysis (ml-25m)

## Findings

1. 49.8% of ratings are 4.0 or higher, so the positive threshold of 4.0 labels 49.8% of interactions as positives.
2. Median user has 71 ratings; the heaviest user has 32,202. Median movie has 6 ratings; 68.8% of movies have fewer than 20.
3. Matrix density is 0.260% (162,541 users x 59,047 movies), which is why a sparse CSR matrix is required.
4. Rating volume peaks in 2016 with 1,756,695 ratings, so time-aware splitting matters: tastes and catalogue drift.
5. Popularity is concentrated: the top 1% of movies take 47.6% of ratings and the top 10% take 94.0%, so popularity is a strong baseline.
6. Drama is the largest genre in 7 of 7 decades since 1950; the leading genre by decade is 1950s Drama, 1960s Drama, 1970s Drama, 1980s Drama, 1990s Drama, 2000s Drama, 2010s Drama.
7. Correlation between log popularity and mean rating is 0.18: popular movies are rated higher, which a popularity model exploits.
8. A UMAP of genome-tag vectors shows movies cluster by genre, supporting content-based similarity for diversity and cold start.

## Figures

![eda_genre_by_decade](figures/eda_genre_by_decade.png)
![eda_genre_popularity](figures/eda_genre_popularity.png)
![eda_long_tail](figures/eda_long_tail.png)
![eda_popularity_concentration](figures/eda_popularity_concentration.png)
![eda_popularity_vs_rating](figures/eda_popularity_vs_rating.png)
![eda_rating_distribution](figures/eda_rating_distribution.png)
![eda_ratings_over_time](figures/eda_ratings_over_time.png)
![eda_sparsity](figures/eda_sparsity.png)
![eda_umap](figures/eda_umap.png)

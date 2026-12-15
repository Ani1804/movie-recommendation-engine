# Data dictionary (ml-25m)

## genome_tags
- rows: 1,128

| column | dtype | missing |
|---|---|---|
| tagId | int64 | 0.00% |
| tag | str | 0.00% |

## links
- rows: 62,423

| column | dtype | missing |
|---|---|---|
| movieId | int64 | 0.00% |
| imdbId | string | 0.00% |
| tmdbId | float64 | 0.17% |

## movies
- rows: 62,423

| column | dtype | missing |
|---|---|---|
| movieId | int64 | 0.00% |
| title | str | 0.00% |
| genres | str | 0.00% |
| title_clean | str | 0.00% |
| year | float64 | 0.66% |
| genres_list | object | 0.00% |

## ratings
- rows: 25,000,095

| column | dtype | missing |
|---|---|---|
| userId | int32 | 0.00% |
| movieId | int32 | 0.00% |
| rating | float32 | 0.00% |
| ts | datetime64[us, UTC] | 0.00% |

## tags
- rows: 1,093,360

| column | dtype | missing |
|---|---|---|
| userId | int32 | 0.00% |
| movieId | int32 | 0.00% |
| tag | str | 0.00% |
| ts | datetime64[us, UTC] | 0.00% |

## genome
- matrix shape: (13816, 1128) (float32)

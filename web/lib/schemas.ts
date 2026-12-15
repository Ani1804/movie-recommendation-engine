import { z } from "zod";

export const CatalogueItem = z.object({
  id: z.number().int(),
  title: z.string(),
  year: z.number().int().nullable(),
  genres: z.array(z.string()),
  tags: z.array(z.string()),
  lc: z.number(),
  mr: z.number(),
  count: z.string(),
  tmdbId: z.number().int().nullable(),
});
export type CatalogueItem = z.infer<typeof CatalogueItem>;
export const Catalogue = z.array(CatalogueItem).min(1);

export const FactorsMeta = z.object({
  items: z.number().int(),
  factors: z.number().int(),
  regularization: z.number(),
  alpha: z.number(),
  YtY: z.array(z.array(z.number())),
});
export type FactorsMeta = z.infer<typeof FactorsMeta>;

export const Neighbors = z.object({
  ids: z.array(z.array(z.number().int())),
  sims: z.array(z.array(z.number())),
});

export const GenomeTags = z.object({
  dims: z.number().int(),
  names: z.array(z.string()),
  items: z.array(z.array(z.tuple([z.number().int(), z.number()]))),
});

export const RankerFeatures = z.object({
  features: z.array(z.string()),
  genres: z.array(z.string()),
  year_fill: z.number(),
  sizes: z.object({ als: z.number(), knn: z.number(), content: z.number(), popgenre: z.number() }),
  max_total: z.number().int(),
  pool: z.number().int(),
  n_tags: z.number().int(),
});
export type RankerFeatures = z.infer<typeof RankerFeatures>;

export const TreeNode: z.ZodType<TreeNodeT> = z.lazy(() =>
  z.union([
    z.object({ leaf_index: z.number().int(), leaf_value: z.number() }).passthrough(),
    z
      .object({
        split_feature: z.number().int(),
        threshold: z.union([z.number(), z.string()]),
        decision_type: z.string(),
        default_left: z.boolean(),
        missing_type: z.string(),
        left_child: TreeNode,
        right_child: TreeNode,
      })
      .passthrough(),
  ]),
);
export type TreeNodeT =
  | { leaf_index: number; leaf_value: number }
  | {
      split_feature: number;
      threshold: number | string;
      decision_type: string;
      default_left: boolean;
      missing_type: string;
      left_child: TreeNodeT;
      right_child: TreeNodeT;
    };

export const RankerDump = z.object({
  feature_names: z.array(z.string()),
  tree_info: z.array(z.object({ tree_index: z.number().int(), tree_structure: TreeNode }).passthrough()),
});
export type RankerDump = z.infer<typeof RankerDump>;

export const PopularByGenre = z.record(z.string(), z.array(z.number().int()));
export const Mmr = z.object({ lambda: z.number(), lambdas: z.array(z.number()) });

export const ParityCase = z.object({
  picks: z.array(z.number().int()),
  foldin: z.array(z.number()),
  candidates: z.array(z.number().int()),
  scores: z.array(z.number()),
  top20: z.array(z.number().int()),
  explanations: z.array(z.object({ because: z.number().int(), tags: z.array(z.string()) })),
});
export type ParityCase = z.infer<typeof ParityCase>;
export const ParityCases = z.array(ParityCase);

export const MetricsSummary = z
  .object({
    dataset: z.string(),
    models: z.record(z.string(), z.record(z.string(), z.number())),
    ci: z.record(z.string(), z.array(z.number())),
    ranker_ablation: z.record(z.string(), z.number()),
    shap_top: z.record(z.string(), z.number()),
    rerank: z.object({
      sweep: z.array(z.record(z.string(), z.number())),
      chosen_lambda: z.number(),
    }),
    candidate_curves: z.record(z.string(), z.record(z.string(), z.number())),
    candidate_union_recall: z.number(),
    by_activity: z.record(z.string(), z.record(z.string(), z.number())),
    by_item_popularity_recall20: z.record(z.string(), z.record(z.string(), z.number())),
    rec_share_by_item_bucket: z.record(z.string(), z.record(z.string(), z.number())),
    coldstart: z.record(z.string(), z.unknown()),
    coldstart_web_pipeline: z.record(z.string(), z.record(z.string(), z.record(z.string(), z.number()))),
    new_item: z.record(z.string(), z.unknown()),
  })
  .passthrough();
export type MetricsSummary = z.infer<typeof MetricsSummary>;

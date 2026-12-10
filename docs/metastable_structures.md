# Metastable structures of the six nanocubes

Methods note for the endpoint changepoint analysis. The states are found from distances between endpoint sites. Murata's cation–π and d1 criteria are applied afterward, to say what those states correspond to in the published classification. Each of the six cubes is analyzed on its own. A cluster in one substitution pattern is not a state of another, and an occupancy is the share of that cube's own apo frames. The runs start compact and empty and last 5 ns, so that share, Murata's included, is a relaxation occupancy of the recorded window. The transition counts in section 12 are the same kind of number.

The six cubes are BHHpH, BHHpM, BMHpH, BMHpM, BMMpH, and BMMpM. The name records equatorial substitution, then the pole: H is hydrogen and M is methyl. BHHpM, BMHpM, and BMMpM are Murata's 3₆, 2₆, and 1₆. The three pole-hydrogen cubes are not in that series. Section 10 measures the iodide guest: how often it enters, and what the cage geometry does when it does. Section 11 lists the replicas in which the tight endpoint family is left once, and the frame at which that happens. Section 12 counts how the selected-k clusters follow one another, and lists the handoffs whose matched site pairs differ. Section 13 names, contact by contact, what Murata's metastructures are in each cube, in which order the contacts of a breaking belt edge open and close, and which cluster changes and endpoint site pairs carry them. It ends by comparing each pole-hydrogen cube with its pole-methyl partner, and by separating what the clustering found on its own from what needs the contacts.

## 1. What is measured

An endpoint site is a fused-ring centroid or a single atom site on one of the six monomers. For every pair of monomers the pipeline records the minimum, mean, and maximum site–site distance, and the mean and standard deviation over all such distances. For attribution it also keeps every individual site pair, `endpoint_dist_{i}s{a}_{j}s{b}` (960 columns). These are continuous distances in ångströms. Nothing in this matrix is an open/closed label.

The site index comes from each cube's own hull detection and is not a chemical role. Site 3 is a six-membered ring in BHHpH and a single atom in BMMpM, and site 7 is a ring in both BHH cubes and an atom in the four cubes with equatorial methyls. A label such as `M2S3–M5S3` therefore names a contact inside one cube only. Across cubes, contacts are compared by monomer pair and by where the two monomers sit: on the same pole, as equatorial neighbours (the six d1 edges), or opposite (M0–M3, M1–M4, M2–M5).

Detection and clustering use only columns whose names begin with `endpoint_dist_`. The raw 960 site pairs are left out of detection: they are highly redundant, and after standardization they swamp the monomer-pair summaries. Clustering uses the per-segment mean and standard deviation of the monomer-pair distances. The 960 raw pairs are used only after the clusters exist, to ask which named contacts differ between them.

Two other distances are computed, and are not part of this matrix. Pole cation–π is the distance from a pole pyridinium center to the phenylene center of a locked sandwich. Equatorial d1 is the R2–R3 ipso distance on a locked equatorial edge. Both are measured in a separate motif pass so they can be compared with Murata. `paper_d1_*` and `n_open_cation_pi` are not columns of the clustering.

## 2. Finding the dwells

Each cube is segmented with pruned exact linear time (Pelt) detection on its endpoint-distance summaries. The penalty is that cube's own elbow on a grid referenced to log(n), where n is the median series length. A shared penalty across cubes is not used. The elbows are 4.361 for BHHpH, BHHpM, and BMHpH, 3.466 for BMHpM and BMMpH, and 5.489 for BMMpM.

A segment is a contiguous stretch of one trajectory in which those distances stay in one regime. It is a dwell of the endpoint signal. It is not a free-energy basin, and it is not a Markov state. The endpoint series is sampled every 5 ps. The motif labels used later are computed every 1 ps and are joined onto a segment when the frame falls inside it.

Before clustering, a trajectory is removed if any frame has an assembly radius of gyration above 15 Å or a largest connected component of fewer than six monomers. The component count is the dissociation criterion. The 15 Å gate sits in the gap the 302 replicas actually show: intact cages reach at most 12.2 Å, and the one run that loses a monomer (`BMHpH` `563849`) reaches 34.9 Å on the same frames where the component falls below six. That run is the only exclusion. Loosened but still connected cages, including `BMHpH` `157923`, stay in. Which of the resulting boundaries are worth opening by hand is section 11.

## 3. Clustering, and how k is chosen

Segments of one cube are clustered by Ward's method in the space of their endpoint-distance summaries. The number of clusters is chosen separately for each cube, from the candidates k = 2 through 15. Silhouette is recorded and is not used to choose k.

A candidate passes the chemical gate when the ten site pairs with the largest η² mark at least two clusters of at least five segments, and those clusters differ either in which contacts move or in the sign of the shift (Cohen's d at least 0.5 in both directions). A cluster counts toward those two only if no single replica holds half or more of its frames: a cluster built from one run's excursion is not a state of the ensemble (section 8). The gate inspects a partition that already exists. It does not assign frames.

Among the candidates that pass, each partition is scored by how much variance it explains in cage-geometry descriptors that were withheld from the clustering (the GSA assembly and monomer descriptors, excluding `endpoint_dist_mean`, `endpoint_dist_std`, and the frame-to-frame RMSD). The score is out of bag over replicas: the cluster means are fit without a replica and evaluated on it. Those descriptors are global and do not carry monomer labels, so cutting one deformation into symmetry-related orientations does not improve the score. The reported k is the smallest gated value whose score lies within one replica-bootstrap standard error of the best gated score. The six values are 4, 4, 6, 10, 3, and 4 for BHHpH through BMMpM. The replica condition changes only BMHpH: without it, BMHpH would be cut at k = 4, where the passing split rests on the cluster of replica `157923` alone. BMHpH's held-out score is flat (out-of-bag R² 0.34–0.36 from k = 3 to 15), so its k is set by the gate. A stricter variant that takes the standard error of paired differences between cuts picks k = 13 there, and 6, 4, 14, 3 and 4 for the other cubes. Treat BHHpH (4–6), BMHpH (6–13) and BMHpM (10–14) as ranges. Agreement with Murata's A/B/C1/C2/other labels is computed as normalized mutual information and is stored as an evaluation column. It is not part of the choice.

Cluster integers are arbitrary. They are not matched across cubes or across two values of k for the same cube.

### Pipeline

The choice is two passes over cuts that already exist. The first pass asks whether a cut separates named contacts and whether those clusters recur across replicas. The second scores every cut on cage geometry that the clustering never saw, and keeps the smallest cut that passed and that still predicts that geometry within the noise of the best.

```mermaid
flowchart TD
    segs["Own-elbow segments of one cube"] --> byk["Ward cuts k = 2 … 15<br/>clusters/endpoint/by_k/k_XX"]
    pairs["960 site-pair distances"] --> rank
    byk --> rank["Rank pairs by η² at this k<br/>record best cluster and Cohen's d"]
    byk --> replica["Per cluster, share of frames<br/>in the single largest replica"]
    rank --> gate{"Chemical gate"}
    replica --> gate
    gate --> chemcsv["chemical_separation_by_k.csv<br/>pass or fail, and why"]
    gsa["GSA cage geometry<br/>withheld from the clustering"] --> join
    byk --> join["Label each geometry frame<br/>by the segment that covers it"]
    join --> oob["500 replica draws:<br/>fit cluster means on the drawn replicas,<br/>R² on the replicas left out"]
    chemcsv --> pick["Smallest passing k whose<br/>out-of-bag R² is within 1 SE of the best"]
    oob --> pick
    pick --> selected["physical_k_selected.csv<br/>4, 4, 6, 10, 3, 4"]
```

`scripts/compare_endpoint_cluster_k.py --chemical-scan` is the left half, through `chemical_separation_by_k.csv`. `scripts/select_physical_k.py` is the right half. Neither script re-detects changepoints or refits Ward. For the numbers in this note the gate table is `output/endpoint_cluster_chemical_k_own_elbow_replica_aware/chemical_separation_by_k.csv`, and the pick is `output/endpoint_cluster_physical_k_own_elbow/physical_k_selected.csv`.

| Stage | Function | What it writes |
|---|---|---|
| Read one cut | `load_segments_at_k` | labels from `by_k/k_XX/segments_clustered.csv` |
| Rank contacts | `score_cluster_discriminating_features` | η², `best_cluster`, `cohens_d_best` per site pair |
| Replica share | `top_replica_frame_shares` | fraction of a cluster's frames in its largest replica |
| Gate | `assess_chemical_separation` | `chemical_separation` and `fail_reason` |
| Held-out score | `score_held_out_geometry_by_k` | `geometry_r2_oob` and its bootstrap SE |
| Keep a k | `select_k_one_se` | `selected_k` per cube |

### Where the cuts come from

Ward has already been cut at every k from 2 to 15 and written under each cube's own-elbow directory, in `clusters/endpoint/by_k/k_02` through `k_15`. One row of `segments_clustered.csv` is one dwell: `traj_id`, `segment_id`, the frame range, `n_frames`, and `cluster_label`. The chemical scan loads the 960 site-pair segment means once, then for each k replaces the label column by aligning `traj_id` and `segment_id` (`scan_cohort_chemical_k`). Silhouette at that k is copied onto the same row and is stored only. It never enters the gate or the one-SE rule.

### The chemical gate, one cut at a time

For the labels at one k, every site pair is scored by η² of its segment means against the cluster label (section 4). The pair is also given a `best_cluster`, the cluster whose mean differs most from the other segments, and `cohens_d_best`, the signed size of that difference. A positive d is a longer distance in that cluster; a negative d is a shorter one. Pairs are sorted by η². The gate looks at the first ten.

Before those ten are read, each cluster is checked for recurrence. `top_replica_frame_shares` sums `n_frames` by replica inside the cluster and divides the largest replica's frames by the cluster total. With `--max-top-replica-share 0.5`, a cluster at or above one half has its segment count set to 0 for the gate. The segments stay in the partition. They stop counting as a state the ensemble shares. That is why BMHpH at k = 4 fails: the split that would have passed sits on replica `157923`.

A cluster then counts as usable when at least five segments remain. The cut passes `chemical_separation` when the top ten pairs mark at least two usable clusters, and either of these holds:

- the pairs name at least two different contacts (`endpoint_label`), or
- the signed shifts go both ways, with |d| at least 0.5 in each direction (`mixed_cohens_d_signs`).

Otherwise `fail_reason` says why the cut was dropped:

| `fail_reason` | What failed |
|---|---|
| `too_few_usable_clusters` | After the size floor and the replica cap, fewer than two clusters remain |
| `single_marked_cluster` | The top ten pairs all point at one usable cluster |
| `no_distinct_contacts_or_signs` | Two clusters are marked, but the contacts are the same contact and the shifts all lengthen or all shorten |
| empty | The cut passed |

The same ranking also gets a label-shuffle p-value and a Benjamini–Hochberg q-value across the 960 pairs. Those columns are `n_significant_fdr` and `chemical_separation_fdr`. The flag the selector reads is `chemical_separation`, from the top ten pairs. An empty FDR list does not by itself fail a cut: with 960 correlated tests the p-value floor is small, and most pairs clear q < 0.05 once the labels exist.

`scan_chemical_separation_by_k` stacks one row per cube per k into `chemical_separation_by_k.csv`. Columns the later step needs are `cohort`, `k`, `chemical_separation`, `fail_reason`, `silhouette`, and `cluster_sizes`. `single_replica_clusters` lists the clusters the 50% rule zeroed.

### Held-out cage geometry

`select_physical_k.py` reads that table, then scores every k, passing and failing, on the GSA assembly and monomer descriptors. `held_out_geometry_columns` keeps the columns in `GSA_COLS` that are present in `output/gsa_features_by_cube/{CUBE}/*_gsa_features.csv` and drops three: `endpoint_dist_mean` and `endpoint_dist_std`, which duplicate the clustering features, and `assembly_frame_to_frame_rmsd`, which is a frame-to-frame change rather than a property of the dwell. Frames are kept on the endpoint stride, every 5 ps.

Each kept frame inherits the cluster label of the segment that covers it. The geometry columns are z-scored over the cube. Per k the code stores, for every replica and every cluster, the frame count, the sum of each feature, and the sum of squares (`cluster_sufficient_stats`). Any later mean is a ratio of those sums, so the 500 resamples do not revisit the frames.

One resample draws replicas with replacement. Cluster means are fit on the replicas that appear in the draw. R² is evaluated on the replicas that appear in none of the draws. The same 500 draws are used at every k. `geometry_r2_oob` is the mean of those left-out R² values. `geometry_r2_oob_se` is their standard deviation. A cluster that lives in only one replica has no fitted mean when that replica is left out, so its frames are predicted by the grand mean and the cluster adds nothing. The in-sample R², `geometry_r2`, is written beside the out-of-bag score. On nested Ward cuts it rises with k, and the selector does not read it.

The geometry columns carry no monomer index. Two clusters that are the same deformation in two orientations have the same held-out profile, so cutting them apart does not raise the score. That is what lets a later, finer k lose to a smaller one when the extra clusters are orientation copies.

### The one-SE rule

`select_k_one_se` drops every row with `chemical_separation` false. Among the rows that remain it finds the highest `geometry_r2_oob`. Call that best score \(s^\star\) and its bootstrap standard error \(\mathrm{SE}\). The pick is the smallest remaining k whose score is at least \(s^\star - \mathrm{SE}\).

On a toy table the arithmetic is: scores 0.40, 0.50, 0.52 at k = 3, 4, 5, best SE 0.05, so the bar is 0.47. k = 4 clears it and k = 3 does not, so 4 is kept. A higher score at a k that failed the gate is ignored. If the best row has no finite SE, the pick is the gated maximum.

The merged scores are `physical_k_by_k.csv`. The one row per cube is `physical_k_selected.csv`, with `selected_k`, `best_k`, `best_score`, `best_se`, and `gated_k_list`. `gate_only_k` on that table is the smallest passing k with no geometry score applied, so a cube whose score is flat shows the gate and the one-SE rule landing on the same cut. BMHpH is that case: out-of-bag R² stays between 0.34 and 0.36 from k = 3 to 15, and the replica cap is what moves the pick from 4 to 6. `plots/geometry_r2_vs_k.png` draws the score, the SE, an open circle on each passing k, and a star on the pick.

Murata NMI, when `chemical_k_murata_nmi_by_k.csv` is in the same directory, is copied onto the selected row as `murata_nmi_at_selected_k`. It is an evaluation column. The selector never sorts on it.

## 4. Reading a cluster, and merging orientation copies

Once the labels exist, each of the 960 site pairs is scored by how much of its variance lies between clusters. There is one η² per pair, for the whole cube. It is not a variance computed inside one cluster, and it is not a separate number for each segment.

The observation is the segment mean of that pair's distance. Let \(x_i\) be the mean in segment \(i\), \(y_i\) its cluster label, \(\bar{x}\) the mean of those segment means, \(\bar{x}_c\) the mean inside cluster \(c\), and \(n_c\) the number of segments in cluster \(c\). Then

\[
\eta^2 = \frac{\sum_c n_c\,(\bar{x}_c - \bar{x})^2}{\sum_i (x_i - \bar{x})^2}.
\]

The denominator is the scatter of all segment means around the grand mean. The numerator is the scatter of the cluster means around that same grand mean, weighted by cluster size. η² lies between 0 and 1. Zero means every cluster has the same mean distance. One means the segments that share a label share a single distance and the clusters differ. A pair with η² = 0.78 has 78% of its segment-to-segment variance lined up with the cluster label, and the remaining 22% is variation among segments that carry the same label. Pairs are sorted by this fraction. Those at the top are the distances that separate the clusters. The formula is the ordinary correlation ratio from a one-way analysis of variance (`_eta_squared` in `src/ChangepointAnalysis/reporting.py`). It is not partial η², and it is not adjusted for the number of clusters, so it rises with k and is compared only within a cube.

The permutation p-value asks whether that η² is larger than the η² obtained when the same segments are given the cluster labels at random. The distances stay fixed. The label vector is shuffled 999 times, which preserves the cluster sizes, and the same shuffle is applied to every site pair. With \(N = 999\),

\[
p = \frac{1 + \bigl(\text{number of shuffles with }\eta^2 \ge \eta^2_{\text{observed}}\bigr)}{N + 1}.
\]

A small p-value means the pair tracks these labels more tightly than a chance assignment of the same labels. A Benjamini–Hochberg q-value is then taken across the 960 pairs, and a pair is kept as a marker when \(q < 0.05\). Most columns clear that bar. That is expected: the site pairs are strongly correlated, and about 26 principal components account for 80% of their variance, so the list is not 960 independent discoveries.

The p-value calibrates the ranking given the labels. It does not check that the clustering itself was found independently of the endpoint distances. Those clusters were built from monomer-pair summaries of the same distances, so some association is already built in. Which pairs carry the between-cluster difference, beyond a random labeling, is what the shuffle answers. Whether the partition is worth keeping was already decided by the chemical gate and the held-out cage-geometry score in section 3.

Ward keeps the monomer numbering, so one deformation is often stored as several clusters, one for each symmetry-related orientation. To recognize those copies, each cluster is given a deformation profile: the mean change, in ångströms, of every site pair relative to the mean of all clustered segments of that cube. The profile is a vector in the endpoint distances, not in d1 or π. Two profiles are compared as labeled, and again after every monomer relabeling that preserves the cage's directed contact graph (the six pole sandwiches and the six equatorial edges; six such relabelings exist). The Pearson correlation after the best relabeling is the symmetry-aware similarity. Every pair of clusters of the cube is scored. The merge does not depend on which clusters `describe_endpoint_clusters.py --clusters` contrasted for the site-pair ranking.

Clusters of the same cube whose best-relabelled correlation is at least 0.95 are treated as one structure. The link is single-linkage, so a chain of pairs above 0.95 becomes one family even when the farthest pair is weaker. The family is named by its smallest cluster integer. This merge reduces 31 clusters to 22 structures: 4, 3, 4, 5, 3, and 3 for BHHpH through BMMpM. The occupancy of a structure is the sum of its clusters' apo-frame shares inside that cube.

A lower line at 0.90 would still keep BMHpM's six belt-break orientations, but it would also join that family to the intact clusters 3, 5 and 9 (the strongest links are 3–9 at 0.95, 7–9 at 0.91 and 3–7 at 0.89). The 0.95 line leaves those intact clusters as their own structures and still joins the six belt-break copies, whose weakest pair is 7–8 at 0.89 and which join through stronger neighbours (4–7 at 0.96, 1–8 at 0.99). An earlier catalog of 19 structures used 0.90 and only the pairs that had been contrasted. For BMHpM those were clusters 1, 2, 4, 6, 7 and 8, so 3, 5 and 9 could not merge. That count mixed the rule with the contrast set. The numbers in section 7 use all-cluster correlations at 0.95.

## 5. Mapping onto Murata's classification

Murata's metastructures are an operational classification of frames, published with two fixed cutoffs: a pole cation–π contact is open at 6.5 Å or more, and an equatorial d1 is elongated at 7.0 Å or more. A frame with 0, 1, or 2 open pole contacts is A, B, or C1/C2; C2 additionally requires exactly one elongated d1; every other combination, including three or more open pole contacts, is "other". Those rules are implemented in the motif pass and are joined onto the endpoint segments by trajectory and frame. They do not cut the trajectories, and they do not set `cluster_label`. Changing either cutoff changes how a frame is described. It does not move the frame into a different cluster.

The join is restricted to apo frames, those with no iodide inside the cavity (`n_guest_inside_cavity < 1`), matching Murata's non-encapsulated comparison.

A 1 ps frame can cross 7.0 Å or 6.5 Å for a few picoseconds while the endpoint segment stays put. Most runs of an elongated-edge label are such flickers: of the 36 edge labels that hold at least 5% of a cluster's frames, 34 have a median run of 1–7 ps (the other two, 14 and 25 ps, are the single-edge BMHpM clusters 8 and 2). Frames are another matter: for half of those labels, at least 95% of the frames sit in runs of 20 ps or more. The quantity reported from the mapping is therefore the segment majority: the belt state that covers most of the frames in that segment, and the pole-count bin (0, 1, 2, or 3 or more) that covers most of them. Weighted by frames, the majority belt covers 92–100% of a segment in every cluster except BMHpH cluster 0, the single-replica cluster, where it covers 86%. Segments with the same majority belt are summed inside the cluster. `segment_belt.csv` omits a belt that holds less than 5% of the cluster's apo frames and the frame-level table keeps it; section 7 uses every segment (`--min-share 0`).

Two readings come out of that mapping, and both are descriptions of an endpoint cluster rather than new states.

- In BHHpH and BHHpM, the second elongated edge inside a belt-broken cluster is the other d1 of the same opposite-monomer axis (M5–M0 with M2–M3, M0–M4 with M3–M1, M1–M5 with M4–M2). Each monomer is the r3 end of exactly one equatorial edge, so one stretched axis has two edges that can be the long one. The endpoint deformation profiles of those clusters already match after relabeling. The pole count on those segments splits between two open contacts and three or more.
- In the more methylated cubes, one Ward cluster can contain both intact segments whose majority is a single open pole contact and belt-broken segments whose majority is one elongated edge with two open pole contacts. BMMpM cluster 3 is about half edge M0–M4 at two open poles and about half intact at one open pole.

The short names used in the catalog ("compact cage", "belt broken along M5–M0", "one belt break, N orientations") are this translation. The family membership they are attached to was fixed in section 4.

The 6.5 Å and 7.0 Å lines are Murata's, copied so the comparison uses their measurement. The distance histograms are consistent with them: d1 is compact near 4–5 Å when the pole contacts are closed and develops an elongated shoulder near 8–9 Å as they open. A grid of nearby cutoffs moves 3₆ between C2 and "other" and does not improve the match to their Table 1, because in 3₆ the third pole distance often lies close to 6.5 Å. The lines are therefore kept as the published definition and are not refit.

### Site pairs against the continuous d1

The catalog names a belt break from the 7.0 Å majority of one d1 edge. The contacts that mark a cluster are endpoint site pairs, a different set of distances. The correlation between them uses the continuous d1, in ångströms, and does not apply the 7.0 Å line.

Both distances are averaged inside each endpoint segment at the selected k. The d1 mean is taken from the motif pass (`equator_d1_e*`, the R2–R3 ipso distance) over every 1 ps frame from `start_frame` through `end_frame`. The site-pair mean is taken from the endpoint features over the same frame window, which is sampled every 5 ps. Pearson's r is then the correlation of those two segment means across the segments of the cube. A positive r means the site pair is long in the segments where that d1 is long. r is not η²: η² says how well the site pair separates the cluster labels, and r says which d1 edge that site-pair distance moves with.

The ten site pairs with the largest η² leave some clusters out, because a cluster whose distances shift by less than the others never reaches that list. The tables here keep three site pairs for each cluster in `clusters_ranked.csv`: the pairs whose `best_cluster` is that cluster, ordered by η² and then by |Cohen's d|. A cluster that is never the largest one-versus-rest shift of any site pair has no row. In BMHpM that is the compact cage (cluster 0) and the two mostly-compact clusters (5 and 9). BMHpH's compact cage (cluster 1) has two pairs. Replica `587901` of BMMpM has no motif file, so its one segment is omitted (156 of 157).

`scripts/correlate_site_pairs_to_d1.py` writes `docs/figures/si/site_pair_d1_r_{CUBE}.csv`. `strongest_d1` is the edge with the largest |r|, and the six `r_M*` columns are the correlations with every equatorial d1. `panel_b` is the cluster tick on the contact-signature figures (`docs/figures/figure4_contact_signatures.png` for BMHpM, `docs/figures/si/figureS_contact_signatures_{CUBE}.png` for the other five). Those figures still draw the global top ten; the CSV is the per-cluster selection.

On BMHpM the four clean belt-break clusters match one d1 each. The leading equatorial site sits on the named edge and the other five edges stay within |r| = 0.15: M0S2–M4S7 with M0–M4 (r = +0.96), M2S2–M3S7 with M2–M3 (+0.95), M1S2–M5S7 with M1–M5 (+0.97), and M1S7–M3S2 with M3–M1 (+0.97). The shorter pairs kept for the same clusters move with that same edge in the opposite direction (M4S2–M5S3 with M0–M4, r = −0.92). Clusters 7 (M4–M2) and 4 (M5–M0) follow their own edge at r = +0.64 to +0.65 and +0.59 to +0.60. The intact-belt cluster does not: its strongest |r| is 0.35–0.42, and the edge changes from pair to pair.

BHHpH cluster 0 shortens with the M5–M0 d1 (r = −0.74 to −0.87), and the other edges stay within |r| = 0.20. Cluster 1's leading pair, M2S3–M5S3, correlates −0.55 with the M0–M4 d1 and +0.49 with M5–M0; its second pair's largest correlation is with M5–M0 (+0.56). Cluster 3's three pairs have η² of only 0.26–0.28. One of them, M0S3–M3S7, correlates −0.67 with the M4–M2 d1, and the rank-1 pair correlates +0.20. The intact belt follows M5–M0 at |r| = 0.36–0.46.

In BHHpM every kept pair has |r| between 0.43 and 0.53 with its strongest edge, and a second edge is close behind. Cluster 3 is labeled M4–M2; its rank-1 pair correlates more strongly with M2–M3 (r = −0.43) than with M4–M2 (+0.28).

In BMHpH, clusters 5, 3, and 4 follow the edge on their tick: M0–M4 at r = +0.55 to +0.63, M3–M1 at |r| = 0.71–0.81, and M1–M5 at r = −0.56 to −0.60, with M5–M0 still near −0.43 on that last cluster. Cluster 2, labeled M2–M3, has one equatorial pair at r = +0.91 with that d1 (M2S2–M3S7); its other two pairs follow M3–M1. The single-replica cluster follows M4–M2 at +0.58 and M3–M1 near −0.50. The compact cage's two pairs reach |r| ≈ 0.49 on different edges.

In BMMpH the mixed-belt cluster lengthens with the M2–M3 d1 (r = +0.77 to +0.85), and M4–M2 remains at +0.50 to +0.57. The intact belt's leading pair, M1S2–M5S2, correlates −0.94 with the M5–M0 d1 and stays within |r| = 0.09 of the other edges. The compact cage's three pairs spread across M3–M1, M2–M3, and M4–M2 at |r| = 0.48–0.58.

In BMMpM, cluster 3's three equatorial pairs shorten with the M0–M4 d1 (r = −0.77 to −0.81). Cluster 2 lengthens with the M1–M5 d1 (r = +0.66 to +0.81), and M5–M0 stays near +0.50. Cluster 1 is named for M3–M1; its three pairs correlate −0.75 to −0.77 with M2–M3 and −0.53 to −0.55 with M3–M1. The compact cage again splits across edges.

## 6. What a reported structure is

For one cube, at its selected k:

1. The Ward clusters, ranked by share of that cube's apo frames.
2. The orientation families of section 4, which are the distinct endpoint structures.
3. The site pairs that mark them.
4. The Murata composition of section 5, including the segment-majority belt and pole count inside each cluster.

BMHpH cluster 0 is reported separately from the population structures. It is seven segments of one trajectory, `157923`, a cage that loosens late in the run and stays connected, so the QC rule keeps it. Its contacts should not be read as the cohort's. Section 8 reports it, with the other runs the workflow flags, as an outlier.

A cluster in which one replica holds half or more of the frames but which is an orientation copy of a population cluster is reported inside that structure. BMHpH cluster 2 at k = 6 is the one case: 53% of its frames come from `563849_re`, and its profile matches cluster 3 at r = 0.99.

## 7. Results at the label-free k

These results were regenerated on 28 October 2026 with the all-cluster orientation merge of section 4 (r ≥ 0.95). The replica-aware gate of section 3, from 14 October 2026, still sets k at 4, 4, 6, 10, 3 and 4. Each table ranks one cube's structures by their share of that cube's apo frames inside clustered segments. The share is how much of the 5 ns the structure occupies. The runs start compact and empty, so it is a relaxation occupancy, and the Murata percentages in the same rows are shares of the same frames. Rows are not matched across cubes. The A / B / C1 / C2 / other columns are Murata's frame labels from section 5, averaged over the structure's apo frames. The segment-majority columns count every segment, with no 5% floor. A broken-belt segment is one whose majority belt has at least one elongated edge.

### Across the six cubes

Three patterns run across the six cubes. They compare how each cube's own structures look; they do not claim that a structure in one cube is a structure of another.

1. A compact cage (at least 90% A frames, essentially no elongated d1) appears only in the four cubes with equatorial methyls. It holds 90.4% of BMMpH, 76.2% of BMMpM, 42.3% of BMHpH and 38.5% of BMHpM. BHHpH and BHHpM have no such structure. Their intact-belt structures (14.5% and 23.1%) are only 27–32% A, because pole contacts open while the belt holds.
2. Where the belt breaks often, it breaks as one deformation seen in several orientations: two in BHHpM (clusters 1 and 3, r = 0.96), six in BMHpM (one per equatorial edge; weakest pair 0.89, joined through neighbours above 0.95), and two in BMMpM (clusters 2 and 3, r = 0.95). BHHpH's two clean belt-break clusters (0 and 1) match at r = 0.93, below the line, so they stay two structures on different edges. BMHpH has two belt-break structures, each in two orientations (r = 0.97 and 0.98); the two match each other at r = 0.72–0.77, so they stay separate under the whole-cluster rule. The catalog counts them as two. A label-free core/weak split (§9 D3) shows what {4, 5} is: the {2, 3} deformation in two further orientations, mixed with a weaker, non-compact state that makes up 54–61% of their frames. In BMMpH the belt breaks in only 20% of one small cluster, so there is nothing to merge.
3. In the four cubes with equatorial methyls, a broken belt comes with exactly two open pole contacts: 94–100% of broken-belt segments, and none with three or more apart from the loosened BMHpH replica. In BHHpH and BHHpM the same broken-belt frames are counted two ways. Per structure, the belt-break and mixed rows below have three or more poles open in 46.3, 57.0 and 47.8% of BHHpH and in 26.2 and 34.0% of BHHpM; the tables round these to 46 / 57 / 48 and 26 / 34. Pooled over every broken-belt segment in the cube, weighted by the frames each segment covers, the share is 48.5% in BHHpH and 29.6% in BHHpM. That pool is Figure 3c. Murata's scheme files three or more open contacts as "other", and this multi-pole opening is where most of 3₆'s large "other" share comes from.

The per-structure pair is `broken_pct_2_poles` / `broken_pct_3plus_poles` in `output/metastable_structures_physical_k/structures_summary.csv`, written by `scripts/summarize_metastable_structures.py` from `output/metastable_structures_physical_k/min_share_0/segment_belt.csv` (`scripts/categorize_cluster_mixtures.py --min-share 0`). The cube pool is the `3+` column of `output/conformational_landscape_figure/broken_belt_poles.csv`, written by `scripts/plot_conformational_landscape.py` from that same `segment_belt.csv`, and drawn as panel (c) of `docs/figures/figure3_conformational_landscape.png`. For BHHpH through BMMpM that column is 48.5, 29.6, 2.6, 0, 0 and 0%. The 2.6% is the loosened BMHpH replica. The cube bar weights each structure by its broken-belt frames, so a high per-structure share on a small broken-belt slice moves the bar less than a lower share on a large one. In BHHpH those weights are 50.0% (M5–M0, 46.3% at 3+), 28.5% (M0–M4, 47.8%) and 20.1% (mixed belt, 57.0%); the intact belt is 1.3% of the bar. In BHHpM they are 52.7% (two-orientation belt break, 26.2%) and 45.8% (M5–M0, 34.0%); the intact belt is 1.5%. Those weights recover the 48.5% and 29.6% bars.

### BHHpH, k = 4

| Rank | Structure | Clusters | Share of apo frames | Orientations (lowest r) | Segments (replicas) | A / B / C1 / C2 / other (%) | Segment majority: intact / one edge / two+ edges (%) | Broken-belt segments with 2 / 3+ poles open (%) |
|---:|---|---|---:|---|---:|---|---|---|
| 1 | belt broken along M5–M0 | 0 | 36.9% | 1 | 116 (18) | 0.0 / 4.4 / 1.8 / 51.7 / 42.1 | 4 / 88 / 8 | 53 / 46 |
| 2 | mixed belt, largest edge M4–M2 | 3 | 28.1% | 1 | 129 (38) | 6.5 / 15.9 / 16.4 / 25.7 / 35.4 | 49 / 46 / 4 | 42 / 57 |
| 3 | belt broken along M0–M4 | 1 | 20.5% | 1 | 107 (19) | 0.1 / 3.0 / 1.0 / 51.0 / 44.8 | 2 / 98 / 0 | 52 / 48 |
| 4 | intact belt | 2 | 14.5% | 1 | 201 (44) | 26.9 / 28.2 / 30.7 / 6.4 / 7.8 | 94 / 6 / 0 | 84 / 16 |

Clusters 0 and 1 are the two clean belt breaks, on M5–M0 and M0–M4. Their profiles match at r = 0.93 after relabelling, just below 0.95, so they stay two structures. Cluster 3 holds the third axis (edges M4–M2 and M1–M5), but half of its segment frames have an intact majority, and it matches 0 and 1 only at r = 0.80 and 0.74. The intact-belt structure is not compact: its segments have zero, one, two and three or more poles open in 30, 26, 36 and 8% of frames. All ten top site pairs mark the belt-break clusters and are shorter there (Cohen's d −2.3 to −4.0). Five join opposite monomers and five join same-pole neighbours.

### BHHpM (Murata 3₆), k = 4

| Rank | Structure | Clusters | Share of apo frames | Orientations (lowest r) | Segments (replicas) | A / B / C1 / C2 / other (%) | Segment majority: intact / one edge / two+ edges (%) | Broken-belt segments with 2 / 3+ poles open (%) |
|---:|---|---|---:|---|---:|---|---|---|
| 1 | one belt break, 2 orientations | 1, 3 | 41.0% | 2 (0.96) | 188 (26) | 0.0 / 5.7 / 1.4 / 56.0 / 36.9 | 3 / 88 / 8 | 72 / 26 |
| 2 | belt broken along M5–M0 | 0 | 35.9% | 1 | 168 (26) | 0.2 / 8.7 / 2.5 / 47.1 / 41.5 | 4 / 83 / 13 | 59 / 34 |
| 3 | intact belt | 2 | 23.1% | 1 | 182 (50) | 32.1 / 44.8 / 17.2 / 2.8 / 3.0 | 95 / 3 / 2 | 54 / 16 |

Clusters 1 and 3 join at r = 0.96 (edges M0–M4 and M4–M2 / M1–M5). Cluster 0 is the third belt break (M5–M0); it matches them at r = 0.94 and 0.93, below 0.95, so it stays its own structure. The intact-belt structure, cluster 2, holds 98.8% of the cube's A frames and only 1.6% of its C2 and 2.3% of its "other" frames. C2 and "other" fall into the belt-break clusters in similar proportions, so this cut separates belt state and orientation, not C2 from "other". All ten top site pairs mark the belt-break clusters: seven opposite pairs that are shorter in the marked cluster (d −2.7 to −3.4) and three same-pole pairs.

### BMHpH, k = 6

| Rank | Structure | Clusters | Share of apo frames | Orientations (lowest r) | Segments (replicas) | A / B / C1 / C2 / other (%) | Segment majority: intact / one edge / two+ edges (%) | Broken-belt segments with 2 / 3+ poles open (%) |
|---:|---|---|---:|---|---:|---|---|---|
| 1 | compact cage | 1 | 42.3% | 1 | 129 (50) | 95.7 / 4.0 / 0.3 / 0.0 / 0.0 | 100 / 0 / 0 | — |
| 2 | opened cage, 2 orientations | 5, 4 | 36.5% | 2 (0.97) | 85 (29) | 7.4 / 17.9 / 5.6 / 68.6 / 0.6 | 27 / 73 / 0 | 99 / 0 |
| 3 | opened cage, 2 orientations | 3, 2 | 19.7% | 2 (0.98) | 55 (15) | 2.6 / 16.5 / 4.0 / 75.7 / 1.3 | 18 / 82 / 0 | 98 / 0 |
| 4 | loosened single replica, edge M4–M2 | 0 | 1.5% | 1 | 7 (1) | 0.0 / 5.2 / 9.4 / 3.0 / 82.4 | 21 / 29 / 50 | 0 / 100 |

The compact cage, cluster 1, appears in all 50 replicas. The k = 4 cut of the old gate had the same four frame sets; k = 6 splits each belt-break set by edge. Clusters 4 and 5 break at M1–M5/M5–M0 and at M0–M4/M4–M2, and clusters 2 and 3 at M2–M3 and M3–M1; within each pair the profiles match at r = 0.97 and 0.98. The two structures match each other at r = 0.72–0.77 and stay separate. In both, 98–99% of broken-belt segments have exactly two poles open. Cluster 0 is replica `157923` alone; every broken segment in it has three or more poles open, and it is reported separately (sections 6 and 8). At k = 4, six of the ten top site pairs marked that replica. At k = 6 none do: nine mark cluster 5, where same-pole M4–M5 pairs are longer (d +5.6 to +6.3) and equatorial M0–M5 pairs shorter (d −3.5 to −4.0), and one marks cluster 2.

### BMHpM (Murata 2₆), k = 10

| Rank | Structure | Clusters | Share of apo frames | Orientations (lowest r) | Segments (replicas) | A / B / C1 / C2 / other (%) | Segment majority: intact / one edge / two+ edges (%) | Broken-belt segments with 2 / 3+ poles open (%) |
|---:|---|---|---:|---|---:|---|---|---|
| 1 | one belt break, 6 orientations | 1, 2, 6, 7, 4, 8 | 50.3% | 6 (0.89) | 164 (46) | 4.7 / 15.2 / 1.6 / 77.7 / 0.8 | 13 / 87 / 0 | 94 / 0 |
| 2 | compact cage | 0 | 38.5% | 1 | 131 (47) | 96.6 / 3.2 / 0.2 / 0.0 / 0.0 | 100 / 0 / 0 | — |
| 3 | intact belt, M5–M3 often open | 3 | 4.4% | 1 | 38 (16) | 35.9 / 54.1 / 9.1 / 1.0 / 0.0 | 99 / 1 / 0 | 100 / 0 |
| 4 | mostly compact | 5 | 3.7% | 1 | 23 (14) | 53.0 / 32.0 / 10.1 / 1.0 / 3.9 | 100 / 0 / 0 | — |
| 5 | mostly compact | 9 | 3.1% | 1 | 24 (13) | 52.8 / 45.0 / 2.1 / 0.1 / 0.0 | 100 / 0 / 0 | — |

The belt-break structure is six clusters, one for each equatorial edge: in each cluster, 99–100% of the frames with a single long d1 have it on that cluster's edge. Neighbouring copies match at r = 0.96–0.99 after relabelling. The weakest pair is 7–8 at 0.89 (cluster 7 is half intact by segment majority); single linkage still joins all six because 4–7 is 0.96 and 1–8 is 0.99. Together they appear in 46 replicas, and 94% of their broken segments have exactly two poles open, none three or more. The compact cage, cluster 0, holds 83.1% of the cube's A frames. Three small intact structures (3.1–4.4% each) are cages whose pole contacts often open (B 32–54%). They match the belt-break family at r = 0.83–0.91 and stay separate at 0.95. All ten top site pairs mark belt-break orientations: the four equatorial pairs lengthen (d +6.9 to +10.0), the three same-pole pairs shorten (d −9.0 to −12.0), and the three opposite pairs move both ways.

### BMMpH, k = 3

| Rank | Structure | Clusters | Share of apo frames | Orientations (lowest r) | Segments (replicas) | A / B / C1 / C2 / other (%) | Segment majority: intact / one edge / two+ edges (%) | Broken-belt segments with 2 / 3+ poles open (%) |
|---:|---|---|---:|---|---:|---|---|---|
| 1 | compact cage | 0 | 90.4% | 1 | 166 (50) | 100.0 / 0.0 / 0.0 / 0.0 / 0.0 | 100 / 0 / 0 | — |
| 2 | mixed belt, largest edge M2–M3 | 1 | 5.8% | 1 | 24 (12) | 6.7 / 67.3 / 5.4 / 19.8 / 0.8 | 80 / 20 / 0 | 100 / 0 |
| 3 | intact belt, M1–M2 often open | 2 | 3.8% | 1 | 16 (12) | 13.2 / 85.6 / 1.0 / 0.2 / 0.0 | 100 / 0 / 0 | — |

The compact cage appears in every replica and has no pole open in any segment. In cluster 1, 80% of the frames are intact segments, 86% of them with one pole open; the other 20% are single breaks at M2–M3 with two poles open. Cluster 2 is an intact belt with one pole open in 87% of its frames. Nine of the ten top site pairs mark cluster 1 and are longer there (d +3.0 to +3.8): five same-pole M3–M4 pairs, three opposite M0–M3 pairs and one equatorial M2–M3 pair. The tenth, an opposite M1–M4 pair, is shorter in the compact cage. The orientation merge does not join clusters 1 and 2 (r = 0.66): they open different pole contacts.

### BMMpM (Murata 1₆), k = 4

| Rank | Structure | Clusters | Share of apo frames | Orientations (lowest r) | Segments (replicas) | A / B / C1 / C2 / other (%) | Segment majority: intact / one edge / two+ edges (%) | Broken-belt segments with 2 / 3+ poles open (%) |
|---:|---|---|---:|---|---:|---|---|---|
| 1 | compact cage | 0 | 76.2% | 1 | 76 (47) | 99.9 / 0.1 / 0.0 / 0.0 / 0.0 | 100 / 0 / 0 | — |
| 2 | opened cage, 2 orientations | 3, 2 | 15.6% | 2 (0.95) | 54 (19) | 10.3 / 29.5 / 8.9 / 50.1 / 1.2 | 48 / 52 / 0 | 100 / 0 |
| 3 | mixed belt, largest edge M3–M1 | 1 | 8.2% | 1 | 27 (9) | 7.0 / 50.0 / 11.0 / 31.6 / 0.4 | 69 / 31 / 0 | 100 / 0 |

The compact cage appears in 47 of the 51 replicas, has no pole open in any segment, and holds 97.2% of the cube's A frames. Clusters 2 and 3 join at r = 0.95 (edges M1–M5 and M0–M4). Cluster 1 is mixed at M3–M1; it matches them at r = 0.92 and 0.82, so it stays its own structure. The opened pair's segments are either single breaks with exactly two poles open or intact with one pole open. All ten top site pairs mark the non-compact clusters. Equatorial M2–M4 and M0–M5 pairs are shorter there (d −4.8 to −5.9), equatorial M0–M4 pairs are longer (d +4.2 to +4.5), and the two same-pole M4–M5 pairs move in opposite directions.

The apo-frame shares, Murata labels and segment-majority columns for BMMpM cover 50 of its 51 runs. Run `587901`, truncated at 1,460 frames, has no motif file and is left out of them. It is one silent segment in the compact cage, so the segment and replica counts in the table include it. BMMpM is the only cube with a run missing from the motif pass.

## 8. Outlier runs

The workflow also flags runs that behave unlike the rest of their ensemble. It uses two independent signals, and neither is a classification threshold on the cage's conformation.

- **Dissociation.** The assembly QC of section 2 removes a run in which the cage comes apart. One run of the 302 fails: BMHpH `563849`. Its largest connected component drops to five and later four monomers from frame 4778, and its Rg reaches 34.9 Å.
- **Isolation by clustering.** At every Ward cut from k = 2 to 15, a cluster in which one replica holds at least half of the frames is that run's own excursion. A run that is isolated from a small k onward, and at most cuts, differs from the ensemble more than any state the ensemble shares.

Runs first isolated at k ≤ 6 (Rg rank is over all 302 runs, median Rg maximum 10.9 Å):

| Cube | Run | First isolated at k | Cuts isolated (of 14) | Run's share of the cluster | Window (ps) | Rg max (Å), rank | Note |
|---|---|---:|---:|---:|---|---|---|
| BMHpH | `563849` | — | — | — | from 4778 | 34.9, 1 | dissociates; removed by QC |
| BMHpH | `157923` | 2 | 14 | 100% | 2400–4995 | 12.2, 2 | isolated at the selected k; loosened but connected |
| BHHpH | `907683` | 5 | 11 | 100% | 3650–4995 | 11.9, 3 | loosened but connected |
| BHHpH | `874281` | 6 | 10 | 88% | 1350–4695 | 11.7, 4 | returns before the run ends |
| BMHpH | `563849_re` | 6 | 10 | 53% | 325–4995 | 11.1, 61 | re-run of the dissociated run; orientation copy of a population cluster at the selected k (section 6) |
| BMMpH | `790345` | 4 | 12 | 59% | 2650–4995 | 10.8, 184 | small cluster (6 segments, 3 runs) |
| BMMpH | `840361` | 6 | 10 | 64% | 3250–4995 | 10.7, 210 | small cluster (4 segments, 2 runs) |

The clustering never sees Rg. Even so, the three runs it isolates first and most completely in the pole-H cubes, `157923`, `907683` and `874281`, have the second, third and fourth largest Rg maxima of all 302 runs. The only run above them is the one that dissociates. These are cages that loosen late and stay connected, so the QC keeps them by design, and the clustering picks them out on its own. The two BMMpH runs differ by contacts rather than by size (Rg ranks 184 and 210), and their clusters are small. Sixteen more runs are first isolated only at k ≥ 7, with a median Rg rank of 44. Fine cuts carve out single runs, so isolation that begins late carries little weight.

The same 50% share sets the replica condition of the chemical gate (section 3), so a run flagged here cannot by itself make a cut pass. At the selected k, only BMHpH carries flagged clusters: `157923` as its own structure and `563849_re` inside an orientation pair.

## 9. Structural checks on the clusters

The four tests below do not re-segment or choose a new k. They read the Ward labels at the selected k (section 3) and the merged structures of section 7, and ask whether those sets are compact, unimodal, shared across replicas, and whether the orientation merge is supported. The unit is the segment mean, which is what Ward clustered. Distances are a symmetry-adjusted RMSD over the 960 inter-monomer site pairs, in Å: for two vectors x and y, d(x, y) is the minimum over admissible monomer relabellings g of the RMSD between x and y with its columns permuted by g. Nothing is aligned in Cartesian space. The distance describes how the monomers sit relative to one another. It cannot tell a structure from its mirror image; that is settled on coordinates in D1.

Outputs live in `output/endpoint_cluster_validation_physical_k/`. The primary run uses every frame inside a clustered segment, which is what Ward saw. A second run with `--apo-only` repeats Tests A–D after dropping frames that have iodide in the cavity; that filter and its results are in the last subsection.

### D1. Which relabellings are physically admissible

`scripts/check_cage_symmetry.py` builds a compact-cage reference from each local pole-methyl trajectory (`BHHpM_109345`, `BMHpM_109345`, `BMMpM_891249`), then tests the 48 adjacency-preserving monomer permutations: 24 rotations and 24 improper operations. Each relabelled cage is superimposed twice, once with rotations only and once allowing a reflection, using the RDKit heavy-atom graph automorphism inside each monomer. An operation is admissible when it is one of the six contact-graph automorphisms (section 4) and its self-RMSD is within the thermal frame-to-frame RMSD of the same frames. An improper operation can pass only if the cage superimposes on its own mirror image.

All six contact automorphisms pass on every cube. The three proper 3-folds match with a rotation (self-RMSD 0.16–1.26 Å). The inversion and the two S6 6-cycles match only when a reflection is allowed (0.15–1.16 Å) and fail by 10–11 Å with rotations only, so the compact cages are achiral and the mirrors stay in the group. The remaining 42 adjacency permutations fail both tests. Site maps from Hungarian matching of endpoint centroids are the identity: site a stays site a under every admissible operation. The three pole-H cubes have no local trajectory; each inherits the result of the pole-methyl cube with the same equator and is flagged `inferred`. Thermal scales are 0.79 Å (BHH), 0.69 Å (BMH) and 0.62 Å (BMM).

### Test A. Intracluster diameter

For every Ward cluster and every merged structure the script records the maximum, 95th percentile and median pairwise distance, the same three numbers with fixed monomer labels, the pair that sets the maximum, and each member's eccentricity as a robust z-score. Diameters are read against the within-dwell spread (the median frame-to-frame distance inside one segment, 1.03–1.29 Å).

The compact cages are the tightest sets. Their 95th percentiles are 0.73 Å (BMMpM 0), 0.92 Å (BMMpH 0), 1.24 Å (BMHpH 1), 1.43 Å (BMHpM 0), 1.89 Å (BHHpH 2) and 2.16 Å (BHHpM 2). The opened and belt-break clusters sit at 2.3–4.0 Å. Symmetry adjustment shrinks the labelled diameter: a family of orientations that looks 3–4 Å wide at fixed labels is 1.4–2.4 Å after relabelling. The maximum is set by one or two segments and grows with cluster size, so clusters are compared on the 95th percentile and the median. Compact cages still list eccentric members (6–33) because the MAD of a tight set is small; those members remain inside 1.1–1.8 Å of the medoid. BMHpH cluster 0 (`157923` alone) has no eccentric flag and a median of 2.66 Å: it is a loose single-replica set, not a compact outlier.

Separation over the 95th percentile is above 1 only between a compact cage and an opened structure (BMMpM 0: 1.88; BMMpH 0: 1.31; BMHpH 1: 1.19; BHHpM 2: 1.10). Orientation copies of one motif sit at 0.35–0.62, as they should: after the best relabelling they occupy the same region.

### Test B. Distributions inside a cluster

Each observable is the median of the frames inside a segment: pole cation–π (sorted and per sandwich), equatorial d1 and d2, assembly Rg, shape anisotropy and asphericity, the symmetry-adjusted RMSD to the cluster medoid, GSA contact counts, and the number of adjacent interfaces whose minimum endpoint distance exceeds the compact cage's 99th percentile. A one-component and a two-component Gaussian mixture are compared on clusters with at least 15 segments. The flag `two_populations` requires ΔBIC ≥ 10, Ashman's D ≥ 2, a minor component of at least 15% of segments, and those segments from at least three replicas.

Most clusters flag on at least one observable. The flags are not all the same thing.

- **Motif counts.** `n_open_cation_pi`, the second-largest pole distance, `equator_d1_erank1` and `n_broken_adjacent` split the opened clusters. That is the mixture already in section 7: a belt-break cluster still contains intact segments, and an intact cluster still contains frames with one pole open. BMHpM cluster 2 is the exception (`homogeneous` on every observable).
- **Cage geometry.** Compact cages of BMHpM, BMMpH and BMMpM also split on Rg and on the total number of inter-monomer contacts. The compact set is not a single size. BHHpH 0 and BHHpM 0 split on shape anisotropy and on RMSD to the medoid.
- **After reorientation.** The two-population test is repeated on the first principal components of the site-pair vectors after every segment is moved into the family template. A split that disappears was two orientations of one motif. A split that remains is a candidate second deformation. It remains in BHHpH 0, BHHpM 2, BMHpH 1 and 5, BMHpM 0 and 1, BMMpH 2, and BMMpM 1 and 3. The compact-cage splits (BHHpM 2, BMHpH 1, BMHpM 0) are a size or tightness variation, not a second belt motif. The opened-cluster splits that remain line up with the intact / one-edge mix of section 7.

Clusters with fewer than 15 segments (BMHpH 0 and 2) are summarized and not tested.

### Test C. Stability across replicas

Refitting Ward on all replicas reproduces the stored `by_k` labels exactly (ARI = 1) on every cube. Replicas are then split five ways, twenty times. Each held-out segment is assigned to the nearest training centroid, once from a Ward refit on the training replicas and once from the reported labels restricted to those replicas. The two variants agree. A cluster is `reproducible` when coverage of the training 95th-percentile radius is at least 0.8, the deformation-profile r between held-out and training members is at least 0.8, and the top-10 site pairs keep their Cohen's d sign in at least 90% of folds.

| Cube | Reproducible | Not reproducible | Why the others fail |
|---|---|---|---|
| BHHpH | 0, 1 | 2 (sign 0.86), 3 (r 0.64, sign 0.78) | compact cage and cluster 3 mix more than one deformation |
| BHHpM | 0, 3 | 1 (sign 0.83), 2 (sign 0.87) | coverage and r pass; the top-10 signs do not |
| BMHpH | 1, 3, 5 | 0 (single replica), 2 (coverage 0.75, sign 0.78), 4 (r 0.78) | 0 is `157923`; 2 is 53% `563849_re` (section 8) |
| BMHpM | 0, 1, 2, 3, 6, 8, 9 | 4 (sign 0.79), 5 (r 0.77), 7 (sign 0.78) | the half-broken edge (cluster 7) and two small intact sets |
| BMMpH | — | 0, 1, 2 | compact cage: r 0.79; opened: r 0.64–0.65 |
| BMMpM | 0 | 1 (r 0.79), 2 (coverage 0.73, r 0.64), 3 (r 0.77) | the opened pair and the mixed cluster |

Coverage is 0.85–0.94 on every cluster that has more than one replica except BMHpH 2 and BMMpM 2. The stricter gate is the profile r. On a compact cage the deformation vector is near zero, so r between one replica and the rest is noise: BMMpH 0 has coverage 0.94 and sign agreement 0.92, and fails only because r is 0.788. The same holds for many single-replica comparisons inside compact cages. Sign agreement below 0.9 marks clusters whose top contacts are not the same contacts in every replica fold (BHHpH 2 and 3, BHHpM 1 and 2, BMHpM 4 and 7).

### D2–D5. Effects of the symmetry merge

**D2.** Each published family is moved into the orientation of its largest member. The families at r ≥ 0.95 are BHHpM 1+3, the two BMHpH pairs, BMHpM's six belt-break copies, and BMMpM 2+3. BHHpH has no family of two or more clusters. The family's 95th-percentile distance over that member's is 0.95–1.11 (threshold 1.2), so the merge does not inflate the diameter. After reorientation, replica-grouped classification of member identity sits at the label-permutation null for BHHpM 1+3 (0.48 against 0.50) and for the two BMHpH pairs (0.37–0.48 against 0.50). The six BMHpM copies sit at 0.26 against a six-class null of 0.17. BMMpM 2+3 is the exception: balanced accuracy 0.76 against 0.50, energy p = 0.035, so those two clusters still separate after reorientation even though their profiles meet r = 0.95. Energy-distance tests on BHHpM 1+3 and the two BMHpH pairs do not reject a single distribution (p 0.61–0.75). Relabelling shares are 0.57–0.96; the lower values are families whose members already sit near the identity.

**D3.** Pairs that were left apart, or joined only through a chain, should still separate after the same reorientation. Correlations are the all-cluster values of section 4.

| Pair | r in section 4 | Balanced accuracy (null) | Energy p | Separates |
|---|---:|---|---:|---|
| BHHpH 0 vs 1 | 0.93 | 0.46 (0.49) | 0.59 | no |
| BHHpH 3 vs 0 | 0.80 | 0.80 (0.50) | 0.005 | yes |
| BHHpH 3 vs 1 | 0.74 | 0.78 (0.51) | 0.005 | yes |
| BMHpH 4 vs 2 | 0.72 | 0.67 (0.52) | 0.43 | yes |
| BMHpH 4 vs 3 | 0.75 | 0.51 (0.51) | 0.19 | no |
| BMHpH 5 vs 2 | 0.73 | 0.65 (0.50) | 0.57 | yes |
| BMHpH 5 vs 3 | 0.77 | 0.51 (0.48) | 0.48 | no |
| BMMpH 1 vs 2 | 0.66 | 0.76 (0.51) | 0.005 | yes |
| BMMpM 1 vs 3 | 0.82 | 0.62 (0.49) | 0.06 | yes |
| BMHpM 2 vs 7 | 0.90 | 0.90 (0.51) | 0.005 | yes |

BHHpH 0 vs 1 is the pair the 0.95 line just misses (r = 0.93). After reorientation they occupy the same region (the numbers are the former family check). BHHpM cluster 0 matches 1 and 3 at r = 0.94 and 0.93 and is left apart by the same line. BMHpH 4 and 5 against 3 also do not separate: those four clusters are two published structures (4+5 and 2+3) whose profiles already match at r = 0.72–0.77; after reorientation, 4/5 and 3 occupy the same region. The next paragraph tests whether that is a missed merge (it most likely is). BMHpM 2 and 7 stay apart, which is why cluster 7 is in the six-orientation family only by single linkage (through 4–7 at 0.96) and not by complete linkage.

**Is BMHpH {4, 5} a missed merge with {2, 3}?** Yes, most likely. Clusters 4 and 5 are each a mixture: a core that carries the same deformation as {2, 3}, in two further orientations, and a larger part that is a weaker, different state. The whole-cluster r of 0.72–0.77 is the mixture's average, not a second belt-break deformation.

The test asks whether weakly deformed segments inside a cluster pull its deformation profile toward the grand mean and hide a match. If they do, removing them should raise the cross-structure correlation to the level of orientation copies. The split is label-free, so no structural threshold decides it.

`scripts/check_merge_dilution.py` does this with the catalog's own profile and symmetry code:

1. The segments of each cluster are cut in two by Ward on their site-pair segment means, standardized over every clustered segment of the cube (`core_split` in `src/ChangepointAnalysis/cluster_validation.py`). This is the clustering step of the pipeline, applied inside one cluster.
2. The part whose mean lies farther from the grand mean is the core; the other is the weak part. Nothing else names them.
3. Each part gets a deformation profile computed as the catalog computes it: the mean of the 960 site-pair segment means of that part minus the mean over every clustered segment of the cube.
4. Profiles are compared by Pearson r after the best of the six contact automorphisms (section 4). The script also reports the best r over all four core/weak combinations, and matches each weak part to its nearest other cluster.

| Pair | Whole clusters | Cores | Weak parts |
|---|---:|---:|---:|
| 2–3 (same structure) | 0.98 | 1.00 | 0.82 |
| 4–5 (same structure) | 0.97 | 0.99 | 0.96 |
| 2 or 3 vs 4 or 5 (across) | 0.72–0.77 | 0.98–0.99 | 0.63–0.70 |
| 1 (compact cage) vs 2–5 | −0.05 to −0.03 | 0.29–0.39 | 0.02–0.09 |

| Cluster | Core segments (frames) | Weak segments (frames) | Replicas in core (top share) |
|---|---:|---:|---:|
| 2 | 6 (89%) | 4 (11%) | 2 (0.50) |
| 3 | 23 (81%) | 22 (19%) | 7 (0.22) |
| 4 | 9 (39%) | 34 (61%) | 4 (0.33) |
| 5 | 10 (46%) | 32 (54%) | 5 (0.40) |

Each core pair uses the same best relabelling as the whole-cluster pair, so the cores are the same deformation in the orientations the catalog already assigned. Clusters 2 and 3 are mostly core. Clusters 4 and 5 are mostly weak part, and that is what lowers their whole-cluster r with 2 and 3. The weak parts of 4 and 5 match each other (0.96) but not the compact cage (0.02–0.09), so they are a second, consistent state: non-compact, with a milder pattern that resembles cluster 3 at r = 0.86–0.91 without matching it.

**Is the core match an artifact of picking the most deformed segments?** Two checks say no.

- *Calibration on every other pair.* The same split was run on every cluster pair of the other five cubes (`--clusters` with all labels). Selecting extreme segments does inflate r for unrelated pairs: pairs with whole r near 0 rise to 0.15–0.82 on cores, the most for small cores (BMHpM 0–9, 11 and 9 core segments, 0.28 → 0.82). Among cross-family near-misses (whole r ≥ 0.70, at least five core segments per side), the cores mostly stay below the line or fall: BHHpH 0–1 0.93 → 0.88, 1–3 0.74 → 0.81; BMHpM 4–9 0.84 → 0.85, 7–9 0.91 → 0.85, 3–9 0.95 → 0.34. One pair crosses: BHHpM 0–1, already at 0.94, moves to 0.95. Pairs that are already copies stay at 0.94–0.99. Only BMHpH {2, 3} vs {4, 5} moves from well below the line (0.72–0.77) to copy level.
- *Replica bootstrap* (`scripts/bootstrap_core_match.py`). Over 200 draws of replicas with replacement, re-splitting each time, the cross-structure core r has a median of 0.98 (2.5–97.5%: 0.90–0.99) and is ≥ 0.95 in 93–99% of draws. The within-structure values are 0.99 (2–3) and 0.98 (4–5). The cores of 4 and 5 come from four and five replicas (top share 0.33 and 0.40). Cluster 2's core is the thinnest: 6 segments from two replicas, half of them from `563849_re` (§6). Pairs with cluster 2 have 164 usable draws, because its core falls below three segments in the rest. The 3 vs 4/5 pairs, which do not involve cluster 2, give the same answer (median 0.98, P ≥ 0.95 in 95–98% of draws).

**Why the earlier belt-based split said the opposite.** An earlier version of this check split segments by majority belt (an elongated d1 at ≥ 7.0 Å, the threshold from the reference analysis). That gave broken-belt parts at 0.73–0.77 across, and the conclusion "not a missed merge". The post-hoc cross-table (`--belt-crosscheck`, `BMHpH_k06_core_vs_belt.csv`) shows why. Of the 13 and 15 broken-belt segments of clusters 4 and 5, 6 and 7 fall in the weak part. Crossing the 7.0 Å line on one edge does not mean a segment carries the deformation, so the threshold put weak segments in with the deformed ones and kept the dilution. The label-free split separates them, and every intact-belt segment of 4 and 5 (27 of 27, 21 of 21) lands in the weak part. The belt labels describe the parts well after the fact; they were the wrong tool for making the split.

This now agrees with the segment-level classifier and energy tests in the table above, which could not tell 4 or 5 from 3.

**Consequence for the catalog.** The merge rule compares whole clusters, so it still lists BMHpH as four structures. If merges were judged on cores, with at least five core segments per side, BMHpH {2, 3, 4, 5} would be one belt-break deformation in four orientations, and BMHpH would have three structures. The same rule would also join BHHpM 0 with {1, 3} (core r 0.952, a pair already at 0.94 on whole clusters), so BHHpM would have two, and the total would be 20 instead of 22. No other cube changes.

**Decision (Oct 28): the catalog keeps the whole-cluster rule and 22 structures.** The merge rule stays the one stated in section 4, applied to whole clusters, with no second rule added after the fact. BMHpH keeps four structures. In the description, {4, 5} is reported as the {2, 3} belt-break deformation in two further orientations, mixed with a weaker, non-compact state that makes up 54–61% of the frames of each cluster. The core/weak split and the bootstrap are a validation reported here, not a step that changes the catalog.

The per-part counts are `BMHpH_k06_merge_dilution_parts.csv`, the correlations `BMHpH_k06_merge_dilution_pairs.csv`, the pair verdicts `tangled_inspect.csv` and the post-hoc belt table `BMHpH_k06_core_vs_belt.csv`, all under `output/endpoint_cluster_validation_physical_k/merge_dilution/bmhph_listed/`. The all-pair calibration runs are under `merge_dilution/all_pairs/{CUBE}/`, and the bootstrap (`BMHpH_k06_core_bootstrap.csv`, per-draw values and the core replica table) under `merge_dilution/core_bootstrap/`.

**D4.** Families are rebuilt under the admissible group, rotations only, and all six contact relabellings, at copy-r 0.80, 0.85, 0.90 and 0.95, with single and complete linkage. Admissible and contact are the same group (D1), and they give the same families. Under rotations only, BMHpM's six orientations fall into {1, 4, 7} and {2, 6, 8}, as a 3-fold cannot map every equatorial edge onto every other.

At the published rule (single linkage, r = 0.95, admissible group, every cluster of the cube) the counts are those of section 7: 4, 3, 4, 5, 3 and 3. Lowering the line to 0.90 over-merges three cubes: BHHpH joins 0 with 1; BHHpM joins 0 with 1 and 3; BMHpM joins the intact clusters 3, 5 and 9 to the belt-break family, leaving two structures instead of five; BMMpM joins 1 with 2 and 3. Complete linkage at 0.90 splits BMHpM's belt family into {1, 2, 6, 8} and {4, 7} and joins 3 with 9. BHHpH at 0.80 single linkage also joins 3. BMMpH never merges. BMHpH's two opened structures stay separate at every threshold in the grid.

**D5.** Side by side, a merged structure has a 95th-percentile diameter within 3% of its largest member (Test A), inherits that member's two-population flags (Test B), and is reproducible when every member is (Test C). The BMHpM belt-break structure (clusters 1, 2, 4, 6, 7, 8) is the mixed case: four members are reproducible and two are not. BHHpH has no merged structure at 0.95. BMMpM 2+3 is merge-supported on diameter (ratio 1.07) but the two members still separate after reorientation (D2).

### Verdicts at the selected k

One row per Ward cluster. Test A reports the 95th-percentile symmetry-adjusted diameter; `outlier_driven` means at least one member has eccentricity z > 3.5 (and at least 0.5 Å from the others). Test B is `two_populations` if any tested observable meets the four gates above. Test C uses the no-refit hold-out. Test D is `merge_supported` when the cluster belongs to a published family whose p95 ratio is at most 1.2; `not_merged` means the cluster is its own structure. BMHpH 0 has no hold-out (one replica). BHHpH and BMMpH have no published family of two or more clusters.

| Cube | Cluster | Structure (section 7) | p95 (Å) | Test B | Test C | Test D |
|---|---:|---|---:|---|---|---|
| BHHpH | 0 | belt broken along M5–M0 | 3.56 | two populations | reproducible | not merged |
| BHHpH | 1 | belt broken along M0–M4 | 3.26 | two populations | reproducible | not merged |
| BHHpH | 2 | intact belt | 1.89 | two populations | not reproducible (sign 0.86) | not merged |
| BHHpH | 3 | mixed belt, largest edge M4–M2 | 3.74 | two populations | not reproducible (r 0.64) | not merged |
| BHHpM | 0 | belt broken along M5–M0 | 3.74 | two populations | reproducible | not merged |
| BHHpM | 1 | one belt break, 2 orientations | 4.02 | two populations | not reproducible (sign 0.83) | merge supported |
| BHHpM | 2 | intact belt | 2.16 | two populations | not reproducible (sign 0.87) | not merged |
| BHHpM | 3 | one belt break, 2 orientations | 3.34 | two populations | reproducible | merge supported |
| BMHpH | 0 | loosened single replica | 3.20 | untested (7 segments) | single replica | not merged |
| BMHpH | 1 | compact cage | 1.24 | two populations | reproducible | not merged |
| BMHpH | 2 | opened cage, 2 orientations | 2.35 | untested (10 segments) | not reproducible (coverage 0.75) | merge supported |
| BMHpH | 3 | opened cage, 2 orientations | 2.48 | two populations | reproducible | merge supported |
| BMHpH | 4 | opened cage, 2 orientations | 2.34 | two populations | not reproducible (r 0.78) | merge supported |
| BMHpH | 5 | opened cage, 2 orientations | 2.27 | two populations | reproducible | merge supported |
| BMHpM | 0 | compact cage | 1.43 | two populations | reproducible | not merged |
| BMHpM | 1 | one belt break, 6 orientations | 2.37 | two populations | reproducible | merge supported |
| BMHpM | 2 | one belt break, 6 orientations | 1.78 | homogeneous | reproducible | merge supported |
| BMHpM | 3 | intact belt, M5–M3 often open | 1.91 | two populations | reproducible | not merged |
| BMHpM | 4 | one belt break, 6 orientations | 2.50 | two populations | not reproducible (sign 0.79) | merge supported |
| BMHpM | 5 | mostly compact | 1.73 | two populations | not reproducible (r 0.77) | not merged |
| BMHpM | 6 | one belt break, 6 orientations | 1.98 | two populations | reproducible | merge supported |
| BMHpM | 7 | one belt break, 6 orientations | 2.39 | two populations | not reproducible (sign 0.78) | merge supported |
| BMHpM | 8 | one belt break, 6 orientations | 1.59 | two populations | reproducible | merge supported |
| BMHpM | 9 | mostly compact | 1.34 | two populations | reproducible | not merged |
| BMMpH | 0 | compact cage | 0.92 | two populations | not reproducible (r 0.79) | not merged |
| BMMpH | 1 | mixed belt, largest edge M2–M3 | 2.31 | two populations | not reproducible (r 0.64) | not merged |
| BMMpH | 2 | intact belt, M1–M2 often open | 1.85 | two populations | not reproducible (r 0.65) | not merged |
| BMMpM | 0 | compact cage | 0.73 | two populations | reproducible | not merged |
| BMMpM | 1 | mixed belt, largest edge M3–M1 | 3.08 | two populations | not reproducible (r 0.79) | not merged |
| BMMpM | 2 | opened cage, 2 orientations | 3.13 | two populations | not reproducible (coverage 0.73) | merge supported |
| BMMpM | 3 | opened cage, 2 orientations | 3.11 | two populations | not reproducible (r 0.77) | merge supported |

The table is `validation_summary.csv`. Cluster-level numbers are in `cluster_diameter.csv`, `two_population.csv`, `replica_holdout_by_cluster.csv` and `merge_member_checks.csv`.

### Apo-only: the same tests without iodide in the cavity

Ward clustered the endpoint-distance summaries of every frame inside a clustered segment. That includes frames in which one or more iodide ions sit in the cavity. The Murata mapping in section 5 and the occupancies in section 7 do not: they keep only apo frames, those with `n_guest_inside_cavity < 1`, matching Murata's non-encapsulated comparison. Occupancy is not a rare excursion, and it falls as methylation increases. What the guest does to the cage is section 10. On the GSA series used for the filter (1 ps, after the same assembly QC that drops BMHpH `563849`):

| Cube | Frames | Apo (`n_guest_inside_cavity < 1`) | Occupied |
|---|---:|---:|---:|
| BHHpH | 250,000 | 53.9% | 46.1% |
| BHHpM | 250,000 | 74.2% | 25.8% |
| BMHpH | 251,326 | 57.5% | 42.5% |
| BMHpM | 250,000 | 78.7% | 21.3% |
| BMMpH | 250,000 | 89.6% | 10.4% |
| BMMpM | 249,657 | 92.1% | 7.9% |

`--apo-only` is a second pass of Tests A–D on that apo subset, not a new segmentation and not a new k. The script does not drop segments, does not change `cluster_label`, and does not recompute the 960 site-pair segment means that Ward used. It only filters the 1 ps motif and GSA series before those series are reduced to segment medians for Test B, and it filters the small frame sample that sets the within-dwell thermal scale. The filter is `filter_non_encapsulated(..., traj_filter="frames")` in `src/ChangepointAnalysis/murata_rmsd.py`: a frame is dropped when `n_guest_inside_cavity ≥ 1`. A replica that encapsulates in some frames is kept; only the occupied frames are removed. That is Murata's RMSD-caption rule, not the stricter “never encapsulate” rule that would drop a whole trajectory after one visit.

Because Tests A, C and D read the stored Ward labels and the site-pair segment means, they are identical in the two runs: the same p95, the same hold-out coverage and profile r, the same merge ratios and negative-control separations. Test B can change, because pole cation–π, equatorial d1, Rg, shape and contact counts are recomputed on the apo frames inside each segment. A segment that is mostly occupied can lose its motif or GSA median if too few apo frames remain.

The apo-only files are under `output/endpoint_cluster_validation_physical_k/apo_only/`. Test B changes on two clusters; every other verdict is unchanged.

| Cube | Cluster | Test B, all frames | Test B, apo-only | What changed |
|---|---:|---|---|---|
| BMHpM | 2 | homogeneous | two populations | `n_active_interfaces` minor share rises from 0.14 to 0.18, just over the 15% gate |
| BMMpM | 2 | two populations | homogeneous | 14 of 16 segments still have motif/GSA medians, below the 15-segment floor; the site-pair observables that remain (n = 16) are homogeneous |

BMHpM 2 is one orientation of the six-edge belt-break family. Removing occupied frames slightly reweights its GSA contact counts and crosses the two-population gate on that one column. BMMpM 2 is the smallest orientation of the opened cage (16 segments). After the apo filter it no longer has enough motif/GSA medians to be tested on those columns, so the cluster verdict falls back to the site-pair observables, which stay homogeneous. Neither change moves Test C or Test D, and neither is a new structure. The rest of the table in the previous subsection is the apo-only table as well.

## 10. Iodide in the cavity

The guest is iodide. Every trajectory starts with the cavity empty: `n_guest_inside_cavity` is 0 at frame 0 in all 302 runs. During the run the ion crosses into the cavity, and the fraction of frames with at least one iodide inside is the occupancy in the table of section 9 (46.1% in BHHpH down to 7.9% in BMMpM). Most of the sustained entries below are still inside at the end of the run, so this fraction is a 5 ns relaxation occupancy, as are the apo-frame shares in section 7 and Murata's populations. The raw count flickers at the boundary. Across 986 occupied runs the median length is 2 ps (53% last 1–2 ps; 21% last at least 20 ps). An entry is counted only when the new state persists for at least 20 ps (`guest_events` in `src/ChangepointAnalysis/guest_events.py`). At that gate the six cubes have 49, 25, 40, 24, 13 and 11 entries. Between 69% and 100% of those entries are still inside at the end of the run. The median time of first entry rises with methylation: 1.37, 1.65 and 2.58 ns along the pole-hydrogen series, and 1.65, 2.32 and 3.36 ns along the pole-methyl series.

Those sustained entries and exits line up with cage-geometry breakpoints more often than with the endpoint breakpoints that define the structures above. Within ±50 ps, the fraction of guest events matched to an own-elbow `gsa` breakpoint is 0.80, 0.97, 0.83, 0.89, 0.87 and 1.00, against 0.72, 0.84, 0.66, 0.64, 0.61 and 0.63 under a circular shift of the events inside their own trajectory. The excess is significant in BMHpH, BMHpM, BMMpH and BMMpM (p = 0.009, 0.003, 0.029, 0.007). BHHpH and BHHpM give p = 0.10 and 0.05. The Fisher combination across the six cubes is p = 2.7×10⁻⁶. The same match to endpoint breakpoints is 0.23, 0.30, 0.19, 0.22, 0.07 and 0.00, significant only in BMHpH (p = 0.008), with a combined p of 0.019. On the 167 guest events that do match a cage breakpoint, the guest frame minus the breakpoint frame has median −1 ps and interquartile range −15.5 to +17 ps, with 51% of matches before the breakpoint and 47% after. The two move together, and either can come first.

The size of the geometric change is a separate question from that coincidence, and it is small. Three comparisons use the same replicas. Geometry contrasts drop BMHpH `563849` (section 8). The occupancy percentages above still count its frames.

**Over the whole visit.** Inside one replica, the mean on frames with an iodide in the cavity minus the mean on the empty frames is the association. For assembly Rg, the cavity’s mean inner-atom distance, the endpoint-distance mean and the inter-monomer contact count, that difference sits inside the replica’s own empty-frame spread in every cube (Wilcoxon p > 0.09; the empty-frame standard deviations are about 0.13 Å, 0.12 Å, 0.16 Å and 150 contacts). The same comparison on Murata’s coordinates looks larger before time is accounted for: occupied frames in BHHpH and BMHpH carry +0.28 and +0.26 open pole contacts (p = 0.004 and 0.0001), and the mean equatorial d1 is 0.05–0.15 Å longer in four cubes. Guests are inside later in the run. Fitting `geometry ~ time + occupied` inside each replica and testing the occupancy coefficient across replicas brings the pole-count coefficients to +0.04 and +0.11 (p = 0.66 and 0.47) and the d1 coefficients to within 0.07 Å (p > 0.3). Later frames have more open poles. At a fixed time the occupancy coefficient is consistent with zero.

**At entry.** For each sustained visit the first 100 ps inside is compared with the 100 ps just before, and the replica contributes the mean of its visits. The median change (inside minus before) is:

| Cube | Replicas | Rg (Å) | Cavity (Å) | Endpoint mean (Å) | Contacts | Pore (Å) | d1 (Å) | Open poles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BHHpH | 38 | +0.013 | +0.024 | +0.022 | −25 | +0.04 | −0.014 | 0 |
| BHHpM | 25 | +0.053 | +0.064 | +0.048 | −35 | +0.14 | −0.067 | 0 |
| BMHpH | 34 | +0.029 | +0.034 | +0.046 | −24 | +0.07 | −0.004 | 0 |
| BMHpM | 23 | −0.023 | −0.011 | −0.021 | +1 | −0.02 | −0.028 | 0 |
| BMMpH | 12 | +0.013 | +0.021 | −0.007 | −27 | +0.03 | +0.028 | 0 |
| BMMpM | 11 | −0.007 | −0.005 | −0.070 | +3 | −0.03 | +0.048 | 0 |

BHHpH, BHHpM and BMHpH swell together: the cavity, the endpoint mean and the contact count move in the same direction (cavity p = 0.006, 0.001, 0.0002; contacts p = 0.025, 0.002, 0.004), and in BHHpM and BMHpH the mean pore opens by 0.14 and 0.07 Å. Each of those shifts is a fraction of the empty-frame standard deviation quoted above. The open-pole count has median change 0 in every cube, and so does the fraction of edges at or beyond 7.0 Å. BMHpH’s motif columns use 35 replicas. BMHpM’s window is flat. BMMpH’s mean d1 lengthens by 0.028 Å in all 12 replicas (p = 0.0005), with the elongated fraction still 0. BMMpM’s endpoint mean shortens by 0.070 Å (p = 0.005) and its d1 lengthens by 0.048 Å (p = 0.024).

**When that change happens.** Each sustained entry is placed at time 0 and the coordinates are read from 200 ps before to 200 ps after (`scripts/guest_entry_geometry_response.py`). The step is the mean on [0, 100) ps minus the mean on [−100, 0). The trend already under way is [−100, 0) minus [−200, −100). The kink is the step minus the trend. The same three blocks, drawn at a random time in the same replica, are the null (200 draws). A p-value of 0.005 is the floor of that null. The block means below are unsmoothed. The figure is the same alignment, one coordinate per panel.

`output/guest_cage_geometry/plots/entry_aligned_geometry.png` draws six medians on a shared time axis. The vertical line is the entry. Each curve is the median across replicas at that lag, displayed as an 11 ps centered average, then shifted so that zero is the mean of the unsmoothed median over −200 to −100 ps. A negative ångström on a distance panel is a shorter distance than that early baseline. The average is display only. Colours follow the legend: BHHpH, BHHpM, BMHpH, BMHpM, BMMpH, BMMpM. At time 0 the medians use 38, 25, 34, 23, 12 and 11 replicas. An entry within 200 ps of either end of its trajectory is missing from the early or the late lags, so the block tests, which need all three 100 ps windows, use 36 replicas in BHHpH and the same counts as the trace in the other five cubes. The visit-restricted contrast in the table above drops frames that belong to another sustained visit and requires 20 frames in each window. For cavity radius its median and this plain block-mean median differ by at most 0.002 Å, and for the radius of gyration by at most 0.005 Å. The difference is confined to BHHpH.

The count that places time 0 is the number of iodides within 8 Å of the assembly centre. That is the value left in `n_guest_inside_cavity` by `guest_cavity_and_water_features` (`cavity_radius=8`), which overwrites the 5 Å shell written earlier in the same row.

**Radial minimum.** The top panel is `guest_radial_distance_min`, the closest iodide’s distance to the assembly centre. On the early window the median is 12.2 Å in BHHpH and 14.2 Å in BMMpM, with the other four cubes between them. The curves leave that baseline after about −80 ps, fall through time 0, and level off 9–10.5 Å below it by +100 ps (BHHpH and BHHpM near −9 Å, the other four near −10 to −10.5 Å). They stay on that plateau through +200 ps. In absolute distance the median at the entry frame is 7.5–7.7 Å, just inside the 8 Å count, and 2.7–3.8 Å by +100 ps. The drop drawn from the early baseline is larger than the 6.3–8.1 Å step below, because that step subtracts the mean on [−100, 0), which has already fallen 1.3–2.6 Å, from the mean on [0, 100).

**Guest–cage minimum.** The second panel is `guest_gsa_min_distance`, the closest approach of any iodide to any cage atom. Its absolute median stays at 3.2–3.4 Å for the whole ±200 ps. After the baseline shift the smoothed curves stay within about 0.15 Å of zero. The step across time 0 is a few hundredths of an ångström. The ion is already at contact range with the cage while it is still 12–14 Å from the centre. The sustained entry is the move from that contact inward.

**Cavity radius and assembly Rg.** The third panel is `cavity_inner_atom_distance_mean` and the fourth is `assembly_rg`. Both remain inside about 0.12 Å of the early baseline. Empty-frame standard deviations of those two coordinates are about 0.12 Å and 0.13 Å, so both panels sit inside the cage’s own apo spread. BHHpH, BHHpM and BMHpH rise through the entry. BMHpH is the curve that stays up: at +100 ps the smoothed medians are still +0.08 Å (cavity) and +0.09 Å (Rg), and at +200 ps they are +0.03 Å and +0.06 Å. BMHpM and BMMpM peak at the entry, near +0.07 to +0.10 Å, and are back at the baseline by about +100 ps. BMMpM’s cavity median is already +0.07 Å at −50 ps, so the opening on the yellow curve is in place before the ion crosses 8 Å, and the next 100 ps bring it back. BMMpH moves by a few hundredths of an ångström and is near zero again by +100 ps. These are the same shifts as the table above.

**Contacts.** The fifth panel is `total_inter_monomer_contacts`. Absolute medians at the entry are about 2,030 (BHHpH), 2,090 (BHHpM), 2,300 (BMHpH), 2,310 (BMHpM), 2,730 (BMMpH) and 2,500 (BMMpM). The curves move opposite the radii, on a scale of tens of contacts, against an empty-frame spread of about 150. BMHpH sits about 80 contacts below its baseline from the entry through +100 ps and is still about 50 down at +200 ps. BMHpM falls by about 70 contacts at the entry and is 50–60 contacts above the baseline after +150 ps: the pink recovery on this panel is the same return seen in its radius. BMMpM is about 70 contacts down at −50 ps and has recovered by +50 ps. BHHpM’s deepest point on the smoothed trace is about −80 contacts near +50 ps.

**Open poles.** The bottom panel is `n_open_cation_pi`, the number of pole cation–π contacts at or beyond 6.5 Å (section 5). One frame of one replica is an integer from 0 to 6. The line is the median of those integers, then the 11 ps average, then the baseline subtraction, so the ticks fall on fractions of a contact. A reading of 0.2 is a fifth of one open contact on that averaged median. Through the entry the unsmoothed median is constant: 2 in BHHpH, BHHpM and BMMpM, and 1 in BMHpH, BMHpM and BMMpH. The 100 ps step is 0 in every cube. The departures from zero are a few frames wide and sit in the two smallest cohorts. In BMMpM (11 replicas) the median is 1 on scattered frames between +149 and +183 ps, and the 11 ps average draws that as a dip of about half a contact that is back at the baseline by +190 ps. In BMMpH (12 replicas) the median is 0 or 0.5 on several frames after +188 ps, and the average reaches about −0.6 at +200 ps. In BMHpH the median is 1.25–1.5 on a few frames after +188 ps, drawn as about +0.2. BHHpH and BHHpM stay on zero across the window.

Pore opening and equatorial d1 are aligned in the same run. They are in `entry_aligned_step.csv` and in the paragraphs below.

The iodide’s distance to the cage centre drops 6.3–8.1 Å across the entry in every cube. The preceding 100 ps account for 1.3–2.6 Å of that drop, and the kink clears the null in all six (p = 0.005). The closest iodide–cage distance does not move with it: that step is a few hundredths of an ångström. The ion is already in contact with the cage, and the sustained entry is the move inward from that contact.

The cavity and Rg steps in BHHpH, BHHpM and BMHpH are the ones in the table above, and they exceed a random time (cavity p = 0.015, 0.005, 0.005). The same expansion is already going in the preceding 100 ps, by +0.013, +0.034 and +0.021 Å, and the kink at the entry is consistent with the random-time null (p = 0.39, 0.44, 0.21). The ion arrives while the cage is expanding. The expansion does not speed up when the cavity count flips.

In BMHpM and BMMpM the cage is opening before the entry (Rg trends +0.040 and +0.059 Å) and that opening stops or turns back in the next 100 ps (Rg steps −0.023 and −0.007 Å; kink p = 0.005). The arrival sits at the peak of an opening. The open-pole count has median step 0 in every cube. BHHpM’s mean d1 shortens by 0.073 Å at the crossing (kink p = 0.005). BMMpH and BMMpM lengthen d1 by 0.028 and 0.048 Å (kink p = 0.010 and 0.005). An edge does not cross 7.0 Å on these windows.

**Which structure the guest sits in.** Pooling frames makes occupancy look structure-specific. The intact or compact cluster of section 7 holds 54% of occupied frames and 15% of empty frames in BHHpH (total-variation distance 0.41), and 67% against 39% in BMHpM; in BMMpM the compact cage falls from 76% of empty frames to 29% of occupied frames. That pool weights replicas by how long the visit is. Inside one replica, with at least 20 frames on each side, the median difference in the intact cluster’s share (occupied minus empty) is −0.04, −0.11, −0.07, 0, 0 and 0 (p = 0.40, 0.019, 0.007, 0.81, 0.82, 0.55). The two decreases that clear 0.05, in BHHpM and BMHpH, are about ten percentage points. Replicas that still have 20 empty frames in the second half of the run show a larger drift on those empty frames alone: the intact share falls by a median of 0.08 to 0.38 from the first half to the second (0.77 in BMMpH, six replicas). The section 7 structures are properties of the endpoint distances. A visit moves them by less than the drift the empty cage already has with time.

The dissociation in section 8 happens with the cavity empty. In BMHpH `563849`, `n_guest_inside_cavity` is 0 at frame 4778, where Rg crosses 15 Å and a monomer leaves. Iodide had been inside earlier in that run (1,168 of 5,000 frames).

Pelt cuts on the iodine feature group itself are a different series from these visits. They run at 27–30 segments per trajectory in every cube (`output/iodine_cluster_k_diagnostics/segment_dynamics.csv`), on the same series whose cavity occupancy falls from 46% to 8% (section 9). The iodine group’s range of `n_guest_inside_cavity` inside a segment is about 1, so those cuts are the boundary flicker the 20 ps gate removes. Breakpoint Jaccard between that series and the cage-geometry series matches a cross-trajectory null. The co-timing reported above is the debounced event recall.

`scripts/guest_event_cotiming.py` writes `output/guest_event_cotiming/` (`guest_event_cotiming.csv` at 20 and 50 ps, `guest_dwells.csv`). `scripts/compare_guest_cage_geometry.py` writes `output/guest_cage_geometry/`: `summary_association_raw.csv` and `summary_time_residual.csv` for the whole-visit comparison, `summary_at_entry_100ps.csv` for the table, `intact_cluster_by_occupancy.csv` for the pooled shares and `summary_intact_within_replica.csv` for the within-replica shares. `scripts/guest_entry_geometry_response.py` writes `entry_aligned_traces.csv`, `entry_aligned_step.csv` and `plots/entry_aligned_geometry.png` in the same folder.

## 11. Replicas to annotate

The segments of section 2 are the times at which the endpoint distances change regime. Across the 301 replicas that enter clustering there are 2,110 segments and 1,809 places where one segment ends and the next begins. Of those cuts, 1,336 stay inside one symmetry-merged family. A departure from the tight family happens at 265 cuts, a return at 132, and a change between two deformed families at 69. Seven cuts touch the single-replica family of section 8. The root-mean-square change of the 15 monomer-pair means has median 0.47 Å on a within-family cut and 0.60 Å on a departure from the tight family. The 90th percentile of the within-family cuts is 0.73 Å, and 68 of the 265 departures lie above it. A breakpoint localizes a change in the joint distribution of the endpoint features. The family label is what marks a departure from the tight state, and the size of that departure is often close to the size of a cut that stays inside one family.

The tight family of a cube is the symmetry-merged family whose segments have the lowest mean of the 15 monomer-pair endpoint distances. In every cube that family is the one section 7 calls intact or compact: BHHpH family 2, BHHpM family 2, BMHpH family 1, BMHpM family 0, BMMpH family 0, and BMMpM family 0. Pole cation–π distances and equatorial d1 are not used.

A replica is listed when three things hold. It leaves the tight family once. The boundary is after 200 ps. Both the tight run and the run that follows last at least 400 ps. Consecutive segments of the same family count as one run, so a later PELT cut inside the deformed family is not a second opening. The filter keeps 109 replicas: 4 in BHHpH, 28 in BHHpM, 28 in BMHpH, 16 in BMHpM, 15 in BMMpH, and 18 in BMMpM. BHHpH has 55 adjacent-segment departures from its tight family and 38 returns, which is why only four of its runs have a single departure with long flanks on both sides.

The boundary frame is the last frame of the tight run. The next segment starts five frames later, because the endpoint series is sampled every 5 ps. That boundary frame is the index to open. The monomer pairs to read are the four whose mean changes by the most across it; a positive number is a longer distance in the deformed run. Where the site-pair ranking of section 4 assigns pairs to the destination cluster, those pairs are named with their Cohen's d. The order among the pairs is read on the frames within 100 ps of the boundary. One PELT cut does not put the pairs in order. It returns one time for the whole feature vector, and candidate boundaries lie on the 25 ps search grid.

Six replicas, one per cube, are the ones to open first. Each is the listed replica with the largest score in its cube. The score is the root-mean-square pair change multiplied by the shorter flank in nanoseconds, and the flank is capped at 2 ns so a very long dwell does not outrank a larger rearrangement.

| Cube | Run | Boundary frame | Tight frames | Deformed frames | RMS (Å) | Longer | Shorter | Destination | Monomer pairs (Å) | Site pairs (Cohen's d) |
|---|---|---:|---|---|---:|---:|---:|---|---|---|
| BHHpH | `412897` | 1420 | 0–1420 | 1425–4995 | 0.73 | 3 | 6 | belt broken along M5–M0 | M3–M5 +1.44; M0–M3 +1.39; M1–M2 -1.30; M3–M4 +0.98 | M1S3-M4S2 -4.01; M1S3-M2S1 -3.53; M1S3-M2S0 -3.45 |
| BHHpM | `257803` | 1770 | 0–1770 | 1775–4995 | 0.92 | 6 | 6 | one belt break, 2 orientations | M2–M5 +1.86; M1–M2 +1.81; M0–M2 +1.55; M3–M4 -0.98 | M4S3-M5S2 +2.45; M1S3-M2S2 +2.39 |
| BMHpH | `257803` | 1820 | 0–1820 | 1825–4995 | 1.13 | 7 | 6 | opened cage, 2 orientations | M0–M2 +2.48; M2–M5 +2.15; M1–M2 +1.56; M4–M5 +1.50 | M4S5-M5S1 +6.29; M4S5-M5S2 +6.18; M0S2-M5S3 -3.96 |
| BMHpM | `135789` | 2345 | 0–2345 | 2350–4995 | 1.14 | 8 | 5 | one belt break, 6 orientations | M4–M5 +2.70; M1–M4 +2.27; M3–M4 +1.87; M0–M1 +1.39 | M0S2-M4S7 +10.02; M4S2-M5S3 -9.79 |
| BMMpH | `638933` | 1345 | 0–1345 | 1350–4995 | 1.09 | 9 | 3 | mixed belt, largest edge M2–M3 | M3–M4 +2.51; M0–M3 +2.17; M0–M2 +1.79; M3–M5 +1.34 | M0S6-M3S7 +3.77; M3S7-M4S0 +3.53; M3S7-M4S7 +3.43 |
| BMMpM | `278943` | 2795 | 0–2795 | 2800–4995 | 0.99 | 9 | 3 | mixed belt, largest edge M3–M1 | M1–M2 +2.16; M1–M4 +1.91; M3–M4 +1.68; M0–M1 +1.14 | M2S2-M4S2 -5.90; M2S3-M4S2 -5.48 |

`Longer` and `Shorter` count monomer pairs whose mean changes by more than 0.3 Å. In BMHpM `135789` the destination cluster is marked by M0S2–M4S7 (d = +10.0) and M4S2–M5S3 (d = −9.8), and the monomer pairs M4–M5, M1–M4, M3–M4, and M0–M1 lengthen by 1.4–2.7 Å. BHHpM `257803` is the rearrangement with the smallest net shift of the six: six monomer pairs lengthen and six shorten, and the mean pair shift is +0.21 Å. BMHpH `257803` is the pole-hydrogen case, with M4S5–M5S1 and M4S5–M5S2 longer (d = +6.3 and +6.2) and M0S2–M5S3 shorter (d = −4.0).

All 109 listed replicas are in the next table. Within each cube the six above come first. `output/annotation_replicas/replicas.csv` is the same list, with the score.

| Cube | Run | Boundary frame | Tight frames | Deformed frames | RMS (Å) | Longer | Shorter | Destination | Monomer pairs (Å) |
|---|---|---:|---|---|---:|---:|---:|---|---|
| BHHpH | `412897` | 1420 | 0–1420 | 1425–4995 | 0.73 | 3 | 6 | belt broken along M5–M0 | M3–M5 +1.44; M0–M3 +1.39; M1–M2 -1.30; M3–M4 +0.98 |
| BHHpH | `178323` | 4220 | 0–4220 | 4225–4820 | 0.80 | 7 | 6 | mixed belt, largest edge M4–M2 | M3–M5 +1.95; M0–M4 +1.00; M0–M3 +0.93; M1–M4 -0.92 |
| BHHpH | `157923` | 670 | 0–670 | 675–1470 | 0.55 | 5 | 4 | mixed belt, largest edge M4–M2 | M0–M5 +1.17; M4–M5 +0.93; M1–M2 -0.74; M1–M5 -0.71 |
| BHHpH | `638933` | 495 | 0–495 | 500–1070 | 0.43 | 6 | 2 | mixed belt, largest edge M4–M2 | M0–M1 +0.89; M1–M5 +0.78; M2–M4 +0.71; M4–M5 -0.63 |
| BHHpM | `257803` | 1770 | 0–1770 | 1775–4995 | 0.92 | 6 | 6 | one belt break, 2 orientations | M2–M5 +1.86; M1–M2 +1.81; M0–M2 +1.55; M3–M4 -0.98 |
| BHHpM | `459847` | 1670 | 0–1670 | 1675–4995 | 0.96 | 8 | 4 | one belt break, 2 orientations | M0–M1 +2.12; M1–M4 +1.61; M1–M2 +1.48; M2–M5 -1.09 |
| BHHpM | `278943` | 1445 | 0–1445 | 1450–4995 | 1.05 | 8 | 4 | one belt break, 2 orientations | M4–M5 +2.84; M3–M5 +1.70; M2–M5 +1.61; M1–M5 -0.98 |
| BHHpM | `652329` | 1370 | 0–1370 | 1375–4995 | 1.09 | 8 | 4 | one belt break, 2 orientations | M0–M1 +2.48; M1–M2 +2.13; M1–M4 +2.06; M3–M5 -1.16 |
| BHHpM | `178323` | 1720 | 0–1720 | 1725–4995 | 0.80 | 6 | 4 | one belt break, 2 orientations | M1–M2 +2.22; M2–M5 +1.38; M0–M2 +0.96; M0–M3 -0.75 |
| BHHpM | `618705` | 1120 | 0–1120 | 1125–4995 | 1.08 | 5 | 8 | one belt break, 2 orientations | M1–M4 +2.59; M3–M4 +1.83; M4–M5 +1.77; M2–M5 -1.24 |
| BHHpM | `309743` | 1445 | 0–1445 | 1450–4995 | 0.79 | 9 | 2 | belt broken along M5–M0 | M0–M2 +2.06; M0–M3 +1.51; M0–M1 +0.86; M1–M4 -0.80 |
| BHHpM | `840361` | 1045 | 0–1045 | 1050–4995 | 1.07 | 8 | 5 | belt broken along M5–M0 | M0–M2 +2.48; M0–M3 +2.28; M0–M1 +1.93; M0–M4 +0.69 |
| BHHpM | `216795` | 895 | 0–895 | 900–4995 | 1.15 | 7 | 3 | belt broken along M5–M0 | M0–M2 +2.76; M0–M3 +2.26; M0–M1 +1.98; M1–M4 -1.26 |
| BHHpM | `523409` | 795 | 0–795 | 800–4995 | 1.16 | 9 | 5 | one belt break, 2 orientations | M2–M5 +2.12; M3–M5 +1.93; M3–M4 -1.80; M4–M5 +1.63 |
| BHHpM | `679283` | 1345 | 0–1345 | 1350–4995 | 0.69 | 8 | 4 | belt broken along M5–M0 | M0–M2 +1.47; M0–M3 +1.27; M3–M5 +1.18; M0–M1 +0.81 |
| BHHpM | `123465` | 970 | 0–970 | 975–4995 | 0.86 | 7 | 3 | one belt break, 2 orientations | M3–M4 +2.38; M1–M4 +1.45; M4–M5 +1.39; M0–M2 -0.76 |
| BHHpM | `157923` | 520 | 0–520 | 525–4995 | 1.55 | 8 | 4 | one belt break, 2 orientations | M0–M1 +3.79; M1–M2 +3.07; M1–M4 +2.84; M2–M5 -1.90 |
| BHHpM | `421637` | 720 | 0–720 | 725–4995 | 1.12 | 8 | 3 | one belt break, 2 orientations | M3–M4 +3.25; M1–M4 +1.87; M4–M5 +1.67; M2–M5 -1.00 |
| BHHpM | `836421` | 695 | 0–695 | 700–4045 | 1.09 | 8 | 4 | belt broken along M5–M0 | M0–M2 +2.93; M0–M1 +1.94; M0–M3 +1.63; M4–M5 -0.99 |
| BHHpM | `478345` | 770 | 0–770 | 775–4995 | 0.86 | 5 | 4 | one belt break, 2 orientations | M3–M4 +2.04; M1–M4 +1.82; M4–M5 +1.57; M2–M4 +0.79 |
| BHHpM | `907683` | 545 | 0–545 | 550–4995 | 1.13 | 9 | 4 | one belt break, 2 orientations | M1–M2 +2.82; M0–M2 +2.19; M2–M5 +1.88; M0–M3 -0.98 |
| BHHpM | `639015` | 595 | 0–595 | 600–2545 | 0.97 | 7 | 3 | one belt break, 2 orientations | M3–M4 +2.70; M1–M4 +1.75; M2–M5 -1.15; M4–M5 +1.01 |
| BHHpM | `367425` | 645 | 0–645 | 650–4995 | 0.89 | 4 | 4 | one belt break, 2 orientations | M3–M4 +2.50; M4–M5 +1.48; M1–M4 +1.04; M0–M4 -0.95 |
| BHHpM | `236715` | 545 | 0–545 | 550–4995 | 0.92 | 10 | 3 | belt broken along M5–M0 | M0–M1 +2.23; M2–M4 +1.43; M0–M2 +1.14; M1–M2 -0.95 |
| BHHpM | `590243` | 645 | 0–645 | 650–4995 | 0.73 | 7 | 4 | one belt break, 2 orientations | M0–M1 +1.44; M3–M4 +1.43; M1–M4 +1.29; M2–M5 -0.75 |
| BHHpM | `135789` | 520 | 0–520 | 525–4995 | 0.89 | 6 | 3 | one belt break, 2 orientations | M4–M5 +2.43; M3–M5 +1.65; M2–M5 +1.51; M0–M1 -0.80 |
| BHHpM | `198437` | 420 | 0–420 | 425–4445 | 0.99 | 8 | 5 | belt broken along M5–M0 | M0–M2 +2.29; M0–M1 +1.95; M0–M3 +1.83; M3–M5 +0.98 |
| BHHpM | `891249` | 420 | 0–420 | 425–4995 | 0.95 | 9 | 4 | belt broken along M5–M0 | M0–M2 +2.46; M0–M1 +1.68; M0–M3 +1.57; M3–M5 +0.78 |
| BHHpM | `345477` | 2095 | 75–2095 | 2100–2520 | 0.93 | 7 | 5 | one belt break, 2 orientations | M0–M2 +2.07; M2–M4 +1.85; M2–M5 +1.73; M1–M2 +0.92 |
| BHHpM | `927389` | 520 | 0–520 | 525–2995 | 0.65 | 5 | 4 | one belt break, 2 orientations | M0–M1 +1.80; M3–M5 -0.98; M2–M5 -0.87; M2–M3 +0.75 |
| BHHpM | `638933` | 495 | 0–495 | 500–4995 | 0.68 | 6 | 5 | one belt break, 2 orientations | M0–M1 +1.35; M1–M4 +1.31; M1–M2 +1.18; M1–M5 +0.78 |
| BHHpM | `109345` | 520 | 0–520 | 525–4995 | 0.40 | 4 | 2 | belt broken along M5–M0 | M3–M5 +0.81; M0–M3 +0.74; M1–M3 +0.73; M1–M2 -0.44 |
| BMHpH | `257803` | 1820 | 0–1820 | 1825–4995 | 1.13 | 7 | 6 | opened cage, 2 orientations | M0–M2 +2.48; M2–M5 +2.15; M1–M2 +1.56; M4–M5 +1.50 |
| BMHpH | `203945` | 1570 | 0–1570 | 1575–4995 | 1.04 | 7 | 6 | opened cage, 2 orientations | M4–M5 +2.54; M1–M4 +2.05; M3–M4 +1.57; M0–M1 +1.03 |
| BMHpH | `836421` | 3495 | 0–3495 | 3500–4995 | 1.00 | 6 | 5 | opened cage, 2 orientations | M3–M5 +2.33; M2–M5 +2.12; M4–M5 +1.34; M0–M1 -1.15 |
| BMHpH | `412897` | 1420 | 0–1420 | 1425–4995 | 1.05 | 7 | 5 | opened cage, 2 orientations | M1–M2 +2.45; M1–M4 +2.10; M0–M1 +1.60; M3–M5 -1.04 |
| BMHpH | `523409` | 1345 | 0–1345 | 1350–4995 | 1.09 | 8 | 5 | opened cage, 2 orientations | M0–M1 +2.47; M0–M3 +2.21; M3–M5 +1.55; M0–M2 +1.47 |
| BMHpH | `327545` | 1120 | 0–1120 | 1125–4995 | 1.05 | 8 | 4 | opened cage, 2 orientations | M1–M2 +2.35; M1–M4 +2.17; M3–M4 +1.63; M0–M1 +1.15 |
| BMHpH | `639015` | 1020 | 0–1020 | 1025–4995 | 1.15 | 7 | 4 | opened cage, 2 orientations | M0–M1 +2.66; M0–M3 +2.35; M0–M2 +1.61; M3–M5 +1.51 |
| BMHpH | `421637` | 1145 | 0–1145 | 1150–4995 | 0.93 | 7 | 4 | opened cage, 2 orientations | M4–M5 +1.90; M1–M4 +1.88; M0–M1 +1.44; M3–M4 +1.29 |
| BMHpH | `459847` | 845 | 0–845 | 850–4995 | 1.18 | 7 | 5 | opened cage, 2 orientations | M1–M2 +2.66; M1–M4 +2.24; M3–M4 +1.65; M0–M1 +1.64 |
| BMHpH | `976915` | 820 | 0–820 | 825–4995 | 1.13 | 7 | 5 | opened cage, 2 orientations | M1–M2 +2.63; M1–M4 +2.33; M0–M1 +1.62; M3–M4 +1.53 |
| BMHpH | `157923` | 1170 | 0–1170 | 1175–2395 | 0.75 | 7 | 2 | opened cage, 2 orientations | M0–M2 +2.29; M0–M3 +1.12; M1–M4 -0.83; M2–M5 +0.70 |
| BMHpH | `135789` | 695 | 0–695 | 700–4995 | 1.19 | 7 | 5 | opened cage, 2 orientations | M1–M2 +2.82; M1–M4 +2.35; M0–M1 +1.78; M3–M4 +1.55 |
| BMHpH | `309743` | 1820 | 0–1820 | 1825–2820 | 0.83 | 9 | 2 | opened cage, 2 orientations | M1–M3 +1.92; M1–M2 +1.80; M1–M4 +1.44; M0–M3 +0.62 |
| BMHpH | `216795` | 720 | 0–720 | 725–4995 | 1.11 | 8 | 4 | opened cage, 2 orientations | M3–M5 +2.62; M2–M5 +2.27; M1–M2 +1.57; M4–M5 +1.55 |
| BMHpH | `463019` | 720 | 0–720 | 725–4995 | 1.10 | 8 | 4 | opened cage, 2 orientations | M1–M2 +2.49; M1–M4 +2.26; M3–M4 +1.68; M0–M1 +1.51 |
| BMHpH | `590243` | 720 | 0–720 | 725–4995 | 1.08 | 8 | 4 | opened cage, 2 orientations | M1–M2 +2.35; M1–M4 +2.19; M3–M4 +1.62; M0–M1 +1.49 |
| BMHpH | `765987` | 970 | 0–970 | 975–2220 | 0.73 | 8 | 1 | opened cage, 2 orientations | M1–M2 +1.86; M1–M4 +1.28; M1–M3 +1.05; M4–M5 +0.73 |
| BMHpH | `571893` | 1170 | 0–1170 | 1175–2670 | 0.59 | 7 | 4 | opened cage, 2 orientations | M4–M5 +1.47; M0–M5 +1.05; M0–M2 -0.64; M1–M5 -0.62 |
| BMHpH | `712035` | 795 | 0–795 | 800–4995 | 0.81 | 8 | 4 | opened cage, 2 orientations | M0–M3 +1.57; M3–M4 +1.56; M0–M2 +1.37; M3–M5 +1.08 |
| BMHpH | `238971` | 720 | 0–720 | 725–4995 | 0.85 | 5 | 4 | opened cage, 2 orientations | M4–M5 +1.65; M0–M2 +1.40; M2–M5 +1.33; M0–M4 +1.17 |
| BMHpH | `927389` | 1095 | 0–1095 | 1100–2170 | 0.57 | 5 | 2 | opened cage, 2 orientations | M1–M3 +1.60; M1–M4 +0.98; M2–M5 -0.75; M2–M3 -0.55 |
| BMHpH | `489101` | 520 | 0–520 | 525–4995 | 1.09 | 8 | 5 | opened cage, 2 orientations | M4–M5 +2.27; M1–M4 +2.15; M0–M1 +1.83; M3–M4 +1.32 |
| BMHpH | `358729` | 420 | 0–420 | 425–4995 | 1.10 | 8 | 4 | opened cage, 2 orientations | M4–M5 +2.64; M1–M4 +2.24; M3–M4 +1.62; M0–M1 +1.38 |
| BMHpH | `790345` | 720 | 0–720 | 725–1245 | 0.82 | 8 | 1 | opened cage, 2 orientations | M2–M4 +1.94; M2–M5 +1.24; M1–M4 +1.18; M0–M2 +1.09 |
| BMHpH | `932487` | 1445 | 0–1445 | 1450–2170 | 0.52 | 6 | 2 | opened cage, 2 orientations | M1–M3 +1.52; M1–M4 +0.86; M1–M2 +0.67; M2–M3 -0.43 |
| BMHpH | `587901` | 1070 | 0–1070 | 1075–1895 | 0.44 | 4 | 2 | opened cage, 2 orientations | M0–M4 +1.25; M4–M5 +0.62; M1–M4 +0.57; M0–M5 -0.51 |
| BMHpH | `330238` | 545 | 0–545 | 550–1720 | 0.62 | 8 | 0 | opened cage, 2 orientations | M3–M5 +1.48; M2–M5 +1.12; M0–M5 +0.76; M0–M1 +0.75 |
| BMHpH | `278943` | 420 | 0–420 | 425–1945 | 0.54 | 8 | 1 | opened cage, 2 orientations | M0–M4 +1.34; M4–M5 +0.99; M1–M4 +0.91; M3–M5 +0.50 |
| BMHpM | `135789` | 2345 | 0–2345 | 2350–4995 | 1.14 | 8 | 5 | one belt break, 6 orientations | M4–M5 +2.70; M1–M4 +2.27; M3–M4 +1.87; M0–M1 +1.39 |
| BMHpM | `790345` | 1845 | 0–1845 | 1850–4995 | 1.14 | 7 | 5 | one belt break, 6 orientations | M1–M2 +2.64; M1–M4 +2.16; M0–M1 +1.99; M3–M4 +1.45 |
| BMHpM | `865731` | 3120 | 0–3120 | 3125–4995 | 1.09 | 7 | 4 | one belt break, 6 orientations | M1–M2 +2.42; M1–M4 +2.09; M0–M1 +1.72; M3–M4 +1.62 |
| BMHpM | `367425` | 1220 | 0–1220 | 1225–4995 | 0.94 | 8 | 3 | one belt break, 6 orientations | M0–M2 +2.38; M2–M5 +1.85; M1–M2 +1.62; M4–M5 +0.90 |
| BMHpM | `563849` | 820 | 0–820 | 825–4995 | 1.15 | 7 | 4 | one belt break, 6 orientations | M0–M1 +2.64; M0–M3 +2.24; M0–M2 +1.94; M3–M5 +1.45 |
| BMHpM | `523409` | 1245 | 0–1245 | 1250–2570 | 0.71 | 8 | 0 | one belt break, 6 orientations | M0–M2 +1.73; M2–M4 +1.53; M2–M5 +1.31; M1–M2 +0.51 |
| BMHpM | `236715` | 1620 | 0–1620 | 1625–2595 | 0.64 | 5 | 1 | one belt break, 6 orientations | M0–M1 +1.79; M0–M3 +1.21; M0–M2 +0.88; M0–M5 +0.71 |
| BMHpM | `679283` | 520 | 0–520 | 525–4995 | 1.19 | 7 | 5 | one belt break, 6 orientations | M0–M1 +2.75; M0–M3 +2.35; M0–M2 +1.87; M3–M5 +1.64 |
| BMHpM | `123465` | 3570 | 0–3570 | 3575–4370 | 0.62 | 5 | 1 | one belt break, 6 orientations | M0–M5 +1.75; M0–M1 +1.03; M0–M3 +0.93; M1–M2 +0.71 |
| BMHpM | `927389` | 1995 | 0–1995 | 2000–2620 | 0.80 | 5 | 2 | mostly compact | M3–M4 +1.83; M2–M3 +1.76; M0–M3 +1.68; M1–M3 +0.47 |
| BMHpM | `652329` | 1370 | 0–1370 | 1375–2470 | 0.38 | 5 | 0 | one belt break, 6 orientations | M4–M5 +0.79; M2–M5 +0.72; M1–M4 +0.49; M1–M5 +0.48 |
| BMHpM | `198437` | 1245 | 0–1245 | 1250–2045 | 0.49 | 6 | 2 | intact belt, M5–M3 often open | M3–M5 +1.01; M2–M5 +0.87; M0–M5 +0.78; M0–M1 +0.68 |
| BMHpM | `327545` | 420 | 0–420 | 425–870 | 0.69 | 4 | 2 | mostly compact | M3–M4 +1.90; M0–M3 +1.31; M3–M5 +0.98; M2–M3 +0.80 |
| BMHpM | `736491` | 1370 | 0–1370 | 1375–1920 | 0.49 | 6 | 2 | mostly compact | M0–M1 +0.83; M2–M5 -0.75; M0–M4 +0.74; M0–M3 +0.68 |
| BMHpM | `840361` | 595 | 0–595 | 600–1120 | 0.50 | 6 | 3 | intact belt, M5–M3 often open | M1–M5 +0.98; M1–M4 +0.89; M0–M3 -0.67; M1–M2 +0.66 |
| BMHpM | `478345` | 520 | 0–520 | 525–2270 | 0.43 | 4 | 3 | intact belt, M5–M3 often open | M1–M5 +1.19; M3–M5 +0.62; M2–M5 +0.60; M0–M3 -0.48 |
| BMMpH | `638933` | 1345 | 0–1345 | 1350–4995 | 1.09 | 9 | 3 | mixed belt, largest edge M2–M3 | M3–M4 +2.51; M0–M3 +2.17; M0–M2 +1.79; M3–M5 +1.34 |
| BMMpH | `736491` | 2770 | 0–2770 | 2775–4995 | 0.68 | 6 | 1 | mixed belt, largest edge M2–M3 | M3–M4 +1.80; M2–M3 +1.32; M0–M3 +1.26; M3–M5 +0.56 |
| BMMpH | `765987` | 3470 | 0–3470 | 3475–4995 | 0.69 | 4 | 2 | intact belt, M1–M2 often open | M0–M1 +1.76; M0–M3 +1.40; M0–M5 +1.25; M0–M2 +0.69 |
| BMMpH | `563849` | 3595 | 0–3595 | 3600–4995 | 0.71 | 4 | 2 | mixed belt, largest edge M2–M3 | M0–M2 +1.72; M2–M5 +1.43; M2–M4 +1.40; M1–M2 +0.69 |
| BMMpH | `330238` | 3770 | 0–3770 | 3775–4995 | 0.75 | 5 | 1 | intact belt, M1–M2 often open | M1–M2 +1.90; M1–M4 +1.60; M1–M3 +1.32; M0–M1 +0.82 |
| BMMpH | `513684` | 2845 | 0–2845 | 2850–4170 | 0.69 | 5 | 0 | mixed belt, largest edge M2–M3 | M3–M4 +1.77; M0–M3 +1.41; M2–M3 +1.25; M3–M5 +0.70 |
| BMMpH | `489101` | 2845 | 0–2845 | 2850–4245 | 0.65 | 5 | 1 | mixed belt, largest edge M2–M3 | M3–M4 +1.63; M0–M3 +1.31; M2–M3 +1.21; M3–M5 +0.66 |
| BMMpH | `618705` | 3570 | 0–3570 | 3575–4670 | 0.70 | 5 | 1 | mixed belt, largest edge M2–M3 | M0–M2 +1.76; M2–M5 +1.44; M2–M4 +1.37; M1–M2 +0.62 |
| BMMpH | `345477` | 1945 | 0–1945 | 1950–3070 | 0.61 | 4 | 2 | intact belt, M1–M2 often open | M1–M3 +1.41; M1–M2 +1.28; M1–M4 +1.25; M2–M3 -0.47 |
| BMMpH | `523409` | 4170 | 0–4170 | 4175–4995 | 0.69 | 4 | 2 | intact belt, M1–M2 often open | M1–M2 +1.61; M1–M4 +1.47; M1–M3 +1.46; M2–M3 -0.44 |
| BMMpH | `836421` | 2570 | 0–2570 | 2575–3270 | 0.64 | 4 | 1 | mixed belt, largest edge M2–M3 | M0–M2 +1.59; M2–M5 +1.41; M2–M4 +1.16; M1–M2 +0.59 |
| BMMpH | `412897` | 720 | 0–720 | 725–1545 | 0.61 | 6 | 1 | mixed belt, largest edge M2–M3 | M3–M5 +1.53; M1–M5 +1.24; M2–M5 +1.19; M4–M5 +0.54 |
| BMMpH | `590243` | 845 | 0–845 | 850–1420 | 0.64 | 6 | 1 | mixed belt, largest edge M2–M3 | M3–M4 +1.54; M0–M3 +1.37; M1–M3 +0.88; M3–M5 +0.86 |
| BMMpH | `358729` | 2220 | 0–2220 | 2225–2645 | 0.61 | 4 | 2 | mixed belt, largest edge M2–M3 | M3–M4 +1.43; M2–M3 +1.27; M0–M3 +1.23; M3–M5 +0.56 |
| BMMpH | `236715` | 2445 | 0–2445 | 2450–2870 | 0.52 | 4 | 1 | intact belt, M1–M2 often open | M1–M2 +1.45; M1–M4 +1.13; M1–M3 +0.57; M0–M1 +0.53 |
| BMMpM | `278943` | 2795 | 0–2795 | 2800–4995 | 0.99 | 9 | 3 | mixed belt, largest edge M3–M1 | M1–M2 +2.16; M1–M4 +1.91; M3–M4 +1.68; M0–M1 +1.14 |
| BMMpM | `412897` | 1970 | 0–1970 | 1975–4995 | 0.93 | 6 | 3 | mixed belt, largest edge M3–M1 | M3–M4 +2.40; M0–M3 +2.00; M2–M3 +1.42; M3–M5 +1.06 |
| BMMpM | `459847` | 2995 | 0–2995 | 3000–4995 | 0.82 | 9 | 2 | mixed belt, largest edge M3–M1 | M1–M2 +1.79; M1–M4 +1.43; M3–M4 +1.25; M1–M3 +1.14 |
| BMMpM | `712035` | 2995 | 0–2995 | 3000–4995 | 0.80 | 8 | 3 | opened cage, 2 orientations | M0–M2 +2.00; M2–M5 +1.70; M4–M5 +1.04; M1–M2 +1.01 |
| BMMpM | `754021` | 1395 | 0–1395 | 1400–4220 | 0.95 | 10 | 3 | opened cage, 2 orientations | M0–M1 +1.99; M0–M3 +1.74; M3–M5 +1.69; M1–M5 +0.99 |
| BMMpM | `513684` | 2520 | 425–2520 | 2525–4620 | 0.61 | 5 | 1 | opened cage, 2 orientations | M0–M5 +1.32; M0–M1 +1.31; M0–M3 +1.19; M1–M5 -0.54 |
| BMMpM | `345477` | 1045 | 0–1045 | 1050–4995 | 1.15 | 7 | 3 | opened cage, 2 orientations | M4–M5 +2.50; M1–M4 +2.17; M0–M1 +2.06; M3–M4 +1.53 |
| BMMpM | `874281` | 1145 | 0–1145 | 1150–4995 | 0.92 | 9 | 3 | opened cage, 2 orientations | M3–M5 +2.05; M2–M5 +1.69; M1–M2 +1.44; M4–M5 +1.12 |
| BMMpM | `639015` | 1295 | 0–1295 | 1300–4995 | 0.60 | 4 | 3 | opened cage, 2 orientations | M4–M5 +1.41; M1–M4 +1.32; M0–M4 +1.04; M3–M4 +0.54 |
| BMMpM | `840361` | 4220 | 0–4220 | 4225–4995 | 0.70 | 4 | 2 | mixed belt, largest edge M3–M1 | M3–M4 +1.82; M0–M3 +1.36; M2–M3 +1.28; M3–M5 +0.69 |
| BMMpM | `198437` | 4195 | 0–4195 | 4200–4995 | 0.66 | 4 | 2 | opened cage, 2 orientations | M4–M5 +1.64; M1–M4 +1.40; M0–M4 +1.18; M3–M4 +0.67 |
| BMMpM | `135789` | 4295 | 0–4295 | 4300–4995 | 0.74 | 5 | 2 | mixed belt, largest edge M3–M1 | M3–M4 +1.88; M0–M3 +1.48; M2–M3 +1.39; M3–M5 +0.75 |
| BMMpM | `478345` | 495 | 0–495 | 500–4995 | 1.02 | 9 | 3 | opened cage, 2 orientations | M4–M5 +2.26; M1–M4 +1.93; M0–M1 +1.74; M3–M4 +1.32 |
| BMMpM | `790345` | 645 | 0–645 | 650–2895 | 0.76 | 6 | 2 | mixed belt, largest edge M3–M1 | M1–M2 +1.98; M1–M4 +1.62; M1–M3 +1.23; M0–M1 +0.91 |
| BMMpM | `257803_re` | 3945 | 0–3945 | 3950–4720 | 0.58 | 4 | 2 | opened cage, 2 orientations | M3–M5 +1.36; M2–M5 +1.33; M1–M5 +1.01; M4–M5 +0.58 |
| BMMpM | `309743` | 570 | 0–570 | 575–4420 | 0.68 | 5 | 2 | mixed belt, largest edge M3–M1 | M3–M4 +1.69; M0–M3 +1.41; M2–M3 +1.24; M3–M5 +0.73 |
| BMMpM | `652329` | 1345 | 0–1345 | 1350–1970 | 0.61 | 5 | 1 | opened cage, 2 orientations | M0–M1 +1.48; M0–M3 +1.33; M0–M5 +1.10; M0–M2 +0.52 |
| BMMpM | `932487` | 4420 | 0–4420 | 4425–4995 | 0.48 | 4 | 2 | opened cage, 2 orientations | M4–M5 +1.11; M0–M4 +1.01; M1–M4 +0.95; M3–M4 +0.42 |

Every segment of these 109 replicas is below, ordered by run id within each cube. The role names the segment relative to the one departure. A replica can have several segments inside the tight run and several inside the deformed run; only the family change between those runs is the annotated boundary. Segments before the tight run or after the deformed run are outside that transition. There are 774 segments.

| Cube | Run | Segment | Start frame | End frame | Cluster | Structure | Role |
|---|---|---:|---:|---:|---:|---|---|
| BHHpH | `157923` | 0 | 0 | 170 | 2 | intact belt | tight dwell |
| BHHpH | `157923` | 1 | 175 | 520 | 2 | intact belt | tight dwell |
| BHHpH | `157923` | 2 | 525 | 670 | 2 | intact belt | tight, ends at the boundary |
| BHHpH | `157923` | 3 | 675 | 870 | 3 | mixed belt, largest edge M4–M2 | deformed, starts after the boundary |
| BHHpH | `157923` | 4 | 875 | 1145 | 3 | mixed belt, largest edge M4–M2 | deformed dwell |
| BHHpH | `157923` | 5 | 1150 | 1470 | 3 | mixed belt, largest edge M4–M2 | deformed dwell |
| BHHpH | `157923` | 6 | 1475 | 2945 | 1 | belt broken along M0–M4 | outside the annotated transition |
| BHHpH | `157923` | 7 | 2950 | 3345 | 1 | belt broken along M0–M4 | outside the annotated transition |
| BHHpH | `157923` | 8 | 3350 | 3995 | 1 | belt broken along M0–M4 | outside the annotated transition |
| BHHpH | `157923` | 9 | 4000 | 4345 | 1 | belt broken along M0–M4 | outside the annotated transition |
| BHHpH | `157923` | 10 | 4350 | 4995 | 1 | belt broken along M0–M4 | outside the annotated transition |
| BHHpH | `178323` | 0 | 0 | 95 | 2 | intact belt | tight dwell |
| BHHpH | `178323` | 1 | 100 | 320 | 2 | intact belt | tight dwell |
| BHHpH | `178323` | 2 | 325 | 570 | 2 | intact belt | tight dwell |
| BHHpH | `178323` | 3 | 575 | 1020 | 2 | intact belt | tight dwell |
| BHHpH | `178323` | 4 | 1025 | 1345 | 2 | intact belt | tight dwell |
| BHHpH | `178323` | 5 | 1350 | 2345 | 2 | intact belt | tight dwell |
| BHHpH | `178323` | 6 | 2350 | 3595 | 2 | intact belt | tight dwell |
| BHHpH | `178323` | 7 | 3600 | 4095 | 2 | intact belt | tight dwell |
| BHHpH | `178323` | 8 | 4100 | 4220 | 2 | intact belt | tight, ends at the boundary |
| BHHpH | `178323` | 9 | 4225 | 4545 | 3 | mixed belt, largest edge M4–M2 | deformed, starts after the boundary |
| BHHpH | `178323` | 10 | 4550 | 4820 | 3 | mixed belt, largest edge M4–M2 | deformed dwell |
| BHHpH | `178323` | 11 | 4825 | 4995 | 2 | intact belt | outside the annotated transition |
| BHHpH | `412897` | 0 | 0 | 295 | 2 | intact belt | tight dwell |
| BHHpH | `412897` | 1 | 300 | 470 | 2 | intact belt | tight dwell |
| BHHpH | `412897` | 2 | 475 | 570 | 2 | intact belt | tight dwell |
| BHHpH | `412897` | 3 | 575 | 795 | 2 | intact belt | tight dwell |
| BHHpH | `412897` | 4 | 800 | 1420 | 2 | intact belt | tight, ends at the boundary |
| BHHpH | `412897` | 5 | 1425 | 1920 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpH | `412897` | 6 | 1925 | 2520 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpH | `412897` | 7 | 2525 | 2670 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpH | `412897` | 8 | 2675 | 3920 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpH | `412897` | 9 | 3925 | 4995 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpH | `638933` | 0 | 0 | 145 | 2 | intact belt | tight dwell |
| BHHpH | `638933` | 1 | 150 | 495 | 2 | intact belt | tight, ends at the boundary |
| BHHpH | `638933` | 2 | 500 | 770 | 3 | mixed belt, largest edge M4–M2 | deformed, starts after the boundary |
| BHHpH | `638933` | 3 | 775 | 1070 | 3 | mixed belt, largest edge M4–M2 | deformed dwell |
| BHHpH | `638933` | 4 | 1075 | 1345 | 2 | intact belt | outside the annotated transition |
| BHHpH | `638933` | 5 | 1350 | 4370 | 2 | intact belt | outside the annotated transition |
| BHHpH | `638933` | 6 | 4375 | 4570 | 2 | intact belt | outside the annotated transition |
| BHHpH | `638933` | 7 | 4575 | 4995 | 2 | intact belt | outside the annotated transition |
| BHHpM | `109345` | 0 | 0 | 170 | 2 | intact belt | tight dwell |
| BHHpM | `109345` | 1 | 175 | 520 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `109345` | 2 | 525 | 1570 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpM | `109345` | 3 | 1575 | 2245 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `109345` | 4 | 2250 | 2720 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `109345` | 5 | 2725 | 3470 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `109345` | 6 | 3475 | 3545 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `109345` | 7 | 3550 | 3795 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `109345` | 8 | 3800 | 4070 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `109345` | 9 | 4075 | 4995 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `123465` | 0 | 0 | 295 | 2 | intact belt | tight dwell |
| BHHpM | `123465` | 1 | 300 | 970 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `123465` | 2 | 975 | 1245 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `123465` | 3 | 1250 | 1445 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `123465` | 4 | 1450 | 1745 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `123465` | 5 | 1750 | 2120 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `123465` | 6 | 2125 | 2545 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `123465` | 7 | 2550 | 2670 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `123465` | 8 | 2675 | 4820 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `123465` | 9 | 4825 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `135789` | 0 | 0 | 320 | 2 | intact belt | tight dwell |
| BHHpM | `135789` | 1 | 325 | 520 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `135789` | 2 | 525 | 820 | 3 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `135789` | 3 | 825 | 1420 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `135789` | 4 | 1425 | 1820 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `135789` | 5 | 1825 | 2120 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `135789` | 6 | 2125 | 2470 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `135789` | 7 | 2475 | 3245 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `135789` | 8 | 3250 | 3795 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `135789` | 9 | 3800 | 4995 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 0 | 0 | 295 | 2 | intact belt | tight dwell |
| BHHpM | `157923` | 1 | 300 | 520 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `157923` | 2 | 525 | 970 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `157923` | 3 | 975 | 1395 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 4 | 1400 | 1920 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 5 | 1925 | 2120 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 6 | 2125 | 2620 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 7 | 2625 | 2745 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 8 | 2750 | 3170 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 9 | 3175 | 3320 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 10 | 3325 | 3770 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 11 | 3775 | 4145 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 12 | 4150 | 4495 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `157923` | 13 | 4500 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `178323` | 0 | 0 | 120 | 2 | intact belt | tight dwell |
| BHHpM | `178323` | 1 | 125 | 320 | 2 | intact belt | tight dwell |
| BHHpM | `178323` | 2 | 325 | 1495 | 2 | intact belt | tight dwell |
| BHHpM | `178323` | 3 | 1500 | 1720 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `178323` | 4 | 1725 | 2170 | 3 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `178323` | 5 | 2175 | 3695 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `178323` | 6 | 3700 | 4045 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `178323` | 7 | 4050 | 4645 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `178323` | 8 | 4650 | 4995 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `198437` | 0 | 0 | 145 | 2 | intact belt | tight dwell |
| BHHpM | `198437` | 1 | 150 | 420 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `198437` | 2 | 425 | 645 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpM | `198437` | 3 | 650 | 1045 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `198437` | 4 | 1050 | 1495 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `198437` | 5 | 1500 | 2045 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `198437` | 6 | 2050 | 3270 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `198437` | 7 | 3275 | 3420 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `198437` | 8 | 3425 | 4445 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `198437` | 9 | 4450 | 4745 | 2 | intact belt | outside the annotated transition |
| BHHpM | `198437` | 10 | 4750 | 4995 | 2 | intact belt | outside the annotated transition |
| BHHpM | `216795` | 0 | 0 | 295 | 2 | intact belt | tight dwell |
| BHHpM | `216795` | 1 | 300 | 670 | 2 | intact belt | tight dwell |
| BHHpM | `216795` | 2 | 675 | 895 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `216795` | 3 | 900 | 1495 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpM | `216795` | 4 | 1500 | 2295 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `216795` | 5 | 2300 | 3095 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `216795` | 6 | 3100 | 3370 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `216795` | 7 | 3375 | 3870 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `216795` | 8 | 3875 | 4695 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `216795` | 9 | 4700 | 4995 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `236715` | 0 | 0 | 545 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `236715` | 1 | 550 | 870 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpM | `236715` | 2 | 875 | 1295 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `236715` | 3 | 1300 | 2245 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `236715` | 4 | 2250 | 2870 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `236715` | 5 | 2875 | 3545 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `236715` | 6 | 3550 | 3770 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `236715` | 7 | 3775 | 3920 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `236715` | 8 | 3925 | 4345 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `236715` | 9 | 4350 | 4620 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `236715` | 10 | 4625 | 4995 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `257803` | 0 | 0 | 270 | 2 | intact belt | tight dwell |
| BHHpM | `257803` | 1 | 275 | 520 | 2 | intact belt | tight dwell |
| BHHpM | `257803` | 2 | 525 | 670 | 2 | intact belt | tight dwell |
| BHHpM | `257803` | 3 | 675 | 1045 | 2 | intact belt | tight dwell |
| BHHpM | `257803` | 4 | 1050 | 1395 | 2 | intact belt | tight dwell |
| BHHpM | `257803` | 5 | 1400 | 1770 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `257803` | 6 | 1775 | 2395 | 3 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `257803` | 7 | 2400 | 4370 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `257803` | 8 | 4375 | 4720 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `257803` | 9 | 4725 | 4995 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `278943` | 0 | 0 | 195 | 2 | intact belt | tight dwell |
| BHHpM | `278943` | 1 | 200 | 420 | 2 | intact belt | tight dwell |
| BHHpM | `278943` | 2 | 425 | 1020 | 2 | intact belt | tight dwell |
| BHHpM | `278943` | 3 | 1025 | 1445 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `278943` | 4 | 1450 | 1770 | 3 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `278943` | 5 | 1775 | 1970 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `278943` | 6 | 1975 | 2370 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `278943` | 7 | 2375 | 2595 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `278943` | 8 | 2600 | 3195 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `278943` | 9 | 3200 | 3645 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `278943` | 10 | 3650 | 4070 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `278943` | 11 | 4075 | 4220 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `278943` | 12 | 4225 | 4820 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `278943` | 13 | 4825 | 4995 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `309743` | 0 | 0 | 170 | 2 | intact belt | tight dwell |
| BHHpM | `309743` | 1 | 175 | 1295 | 2 | intact belt | tight dwell |
| BHHpM | `309743` | 2 | 1300 | 1445 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `309743` | 3 | 1450 | 1745 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpM | `309743` | 4 | 1750 | 2170 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `309743` | 5 | 2175 | 3270 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `309743` | 6 | 3275 | 3770 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `309743` | 7 | 3775 | 4545 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `309743` | 8 | 4550 | 4820 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `309743` | 9 | 4825 | 4995 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `345477` | 0 | 0 | 70 | 0 | belt broken along M5–M0 | outside the annotated transition |
| BHHpM | `345477` | 1 | 75 | 470 | 2 | intact belt | tight dwell |
| BHHpM | `345477` | 2 | 475 | 620 | 2 | intact belt | tight dwell |
| BHHpM | `345477` | 3 | 625 | 945 | 2 | intact belt | tight dwell |
| BHHpM | `345477` | 4 | 950 | 1220 | 2 | intact belt | tight dwell |
| BHHpM | `345477` | 5 | 1225 | 1670 | 2 | intact belt | tight dwell |
| BHHpM | `345477` | 6 | 1675 | 1920 | 2 | intact belt | tight dwell |
| BHHpM | `345477` | 7 | 1925 | 2095 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `345477` | 8 | 2100 | 2395 | 3 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `345477` | 9 | 2400 | 2520 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `345477` | 10 | 2525 | 2995 | 2 | intact belt | outside the annotated transition |
| BHHpM | `345477` | 11 | 3000 | 3270 | 2 | intact belt | outside the annotated transition |
| BHHpM | `345477` | 12 | 3275 | 4520 | 2 | intact belt | outside the annotated transition |
| BHHpM | `345477` | 13 | 4525 | 4795 | 2 | intact belt | outside the annotated transition |
| BHHpM | `345477` | 14 | 4800 | 4995 | 2 | intact belt | outside the annotated transition |
| BHHpM | `367425` | 0 | 0 | 120 | 2 | intact belt | tight dwell |
| BHHpM | `367425` | 1 | 125 | 645 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `367425` | 2 | 650 | 1020 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `367425` | 3 | 1025 | 1495 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `367425` | 4 | 1500 | 1845 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `367425` | 5 | 1850 | 2470 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `367425` | 6 | 2475 | 3145 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `367425` | 7 | 3150 | 3270 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `367425` | 8 | 3275 | 3645 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `367425` | 9 | 3650 | 3820 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `367425` | 10 | 3825 | 4295 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `367425` | 11 | 4300 | 4720 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `367425` | 12 | 4725 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `421637` | 0 | 0 | 320 | 2 | intact belt | tight dwell |
| BHHpM | `421637` | 1 | 325 | 720 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `421637` | 2 | 725 | 1020 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `421637` | 3 | 1025 | 1770 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `421637` | 4 | 1775 | 1970 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `421637` | 5 | 1975 | 2545 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `421637` | 6 | 2550 | 3145 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `421637` | 7 | 3150 | 4420 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `421637` | 8 | 4425 | 4495 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `421637` | 9 | 4500 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `459847` | 0 | 0 | 95 | 2 | intact belt | tight dwell |
| BHHpM | `459847` | 1 | 100 | 445 | 2 | intact belt | tight dwell |
| BHHpM | `459847` | 2 | 450 | 570 | 2 | intact belt | tight dwell |
| BHHpM | `459847` | 3 | 575 | 1045 | 2 | intact belt | tight dwell |
| BHHpM | `459847` | 4 | 1050 | 1520 | 2 | intact belt | tight dwell |
| BHHpM | `459847` | 5 | 1525 | 1670 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `459847` | 6 | 1675 | 2120 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `459847` | 7 | 2125 | 2470 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `459847` | 8 | 2475 | 2695 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `459847` | 9 | 2700 | 3195 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `459847` | 10 | 3200 | 3595 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `459847` | 11 | 3600 | 3920 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `459847` | 12 | 3925 | 4670 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `459847` | 13 | 4675 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `478345` | 0 | 0 | 395 | 2 | intact belt | tight dwell |
| BHHpM | `478345` | 1 | 400 | 770 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `478345` | 2 | 775 | 1220 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `478345` | 3 | 1225 | 1670 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `478345` | 4 | 1675 | 3545 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `478345` | 5 | 3550 | 3720 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `478345` | 6 | 3725 | 4620 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `478345` | 7 | 4625 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 0 | 0 | 95 | 2 | intact belt | tight dwell |
| BHHpM | `523409` | 1 | 100 | 495 | 2 | intact belt | tight dwell |
| BHHpM | `523409` | 2 | 500 | 795 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `523409` | 3 | 800 | 1195 | 3 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `523409` | 4 | 1200 | 1970 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 5 | 1975 | 2220 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 6 | 2225 | 2620 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 7 | 2625 | 2970 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 8 | 2975 | 3595 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 9 | 3600 | 3920 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 10 | 3925 | 4370 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 11 | 4375 | 4520 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 12 | 4525 | 4870 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `523409` | 13 | 4875 | 4995 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `590243` | 0 | 0 | 145 | 2 | intact belt | tight dwell |
| BHHpM | `590243` | 1 | 150 | 645 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `590243` | 2 | 650 | 1320 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `590243` | 3 | 1325 | 1645 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `590243` | 4 | 1650 | 2345 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `590243` | 5 | 2350 | 2645 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `590243` | 6 | 2650 | 4570 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `590243` | 7 | 4575 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `618705` | 0 | 0 | 220 | 2 | intact belt | tight dwell |
| BHHpM | `618705` | 1 | 225 | 470 | 2 | intact belt | tight dwell |
| BHHpM | `618705` | 2 | 475 | 870 | 2 | intact belt | tight dwell |
| BHHpM | `618705` | 3 | 875 | 1120 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `618705` | 4 | 1125 | 1520 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `618705` | 5 | 1525 | 2245 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `618705` | 6 | 2250 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `638933` | 0 | 0 | 170 | 2 | intact belt | tight dwell |
| BHHpM | `638933` | 1 | 175 | 495 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `638933` | 2 | 500 | 845 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `638933` | 3 | 850 | 1170 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `638933` | 4 | 1175 | 1420 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `638933` | 5 | 1425 | 2795 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `638933` | 6 | 2800 | 3045 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `638933` | 7 | 3050 | 3420 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `638933` | 8 | 3425 | 4595 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `638933` | 9 | 4600 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `639015` | 0 | 0 | 170 | 2 | intact belt | tight dwell |
| BHHpM | `639015` | 1 | 175 | 595 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `639015` | 2 | 600 | 995 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `639015` | 3 | 1000 | 1295 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `639015` | 4 | 1300 | 1970 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `639015` | 5 | 1975 | 2220 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `639015` | 6 | 2225 | 2545 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `639015` | 7 | 2550 | 2695 | 0 | belt broken along M5–M0 | outside the annotated transition |
| BHHpM | `639015` | 8 | 2700 | 2895 | 1 | one belt break, 2 orientations | outside the annotated transition |
| BHHpM | `639015` | 9 | 2900 | 3670 | 1 | one belt break, 2 orientations | outside the annotated transition |
| BHHpM | `639015` | 10 | 3675 | 4420 | 1 | one belt break, 2 orientations | outside the annotated transition |
| BHHpM | `639015` | 11 | 4425 | 4995 | 1 | one belt break, 2 orientations | outside the annotated transition |
| BHHpM | `652329` | 0 | 0 | 645 | 2 | intact belt | tight dwell |
| BHHpM | `652329` | 1 | 650 | 1020 | 2 | intact belt | tight dwell |
| BHHpM | `652329` | 2 | 1025 | 1370 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `652329` | 3 | 1375 | 1670 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `652329` | 4 | 1675 | 1770 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `652329` | 5 | 1775 | 1945 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `652329` | 6 | 1950 | 2095 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `652329` | 7 | 2100 | 2395 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `652329` | 8 | 2400 | 2895 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `652329` | 9 | 2900 | 3445 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `652329` | 10 | 3450 | 4545 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `652329` | 11 | 4550 | 4770 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `652329` | 12 | 4775 | 4995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `679283` | 0 | 0 | 195 | 2 | intact belt | tight dwell |
| BHHpM | `679283` | 1 | 200 | 1345 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `679283` | 2 | 1350 | 2195 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpM | `679283` | 3 | 2200 | 2545 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `679283` | 4 | 2550 | 3170 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `679283` | 5 | 3175 | 3620 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `679283` | 6 | 3625 | 4120 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `679283` | 7 | 4125 | 4320 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `679283` | 8 | 4325 | 4470 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `679283` | 9 | 4475 | 4995 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `836421` | 0 | 0 | 545 | 2 | intact belt | tight dwell |
| BHHpM | `836421` | 1 | 550 | 695 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `836421` | 2 | 700 | 920 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpM | `836421` | 3 | 925 | 1645 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `836421` | 4 | 1650 | 3495 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `836421` | 5 | 3500 | 3895 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `836421` | 6 | 3900 | 4045 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `836421` | 7 | 4050 | 4370 | 2 | intact belt | outside the annotated transition |
| BHHpM | `836421` | 8 | 4375 | 4995 | 2 | intact belt | outside the annotated transition |
| BHHpM | `840361` | 0 | 0 | 570 | 2 | intact belt | tight dwell |
| BHHpM | `840361` | 1 | 575 | 770 | 2 | intact belt | tight dwell |
| BHHpM | `840361` | 2 | 775 | 1045 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `840361` | 3 | 1050 | 1320 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpM | `840361` | 4 | 1325 | 1945 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `840361` | 5 | 1950 | 2870 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `840361` | 6 | 2875 | 3370 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `840361` | 7 | 3375 | 3545 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `840361` | 8 | 3550 | 3795 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `840361` | 9 | 3800 | 3995 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `840361` | 10 | 4000 | 4620 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `840361` | 11 | 4625 | 4995 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `891249` | 0 | 0 | 195 | 2 | intact belt | tight dwell |
| BHHpM | `891249` | 1 | 200 | 420 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `891249` | 2 | 425 | 745 | 0 | belt broken along M5–M0 | deformed, starts after the boundary |
| BHHpM | `891249` | 3 | 750 | 1295 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `891249` | 4 | 1300 | 1570 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `891249` | 5 | 1575 | 3370 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `891249` | 6 | 3375 | 4045 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `891249` | 7 | 4050 | 4520 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `891249` | 8 | 4525 | 4995 | 0 | belt broken along M5–M0 | deformed dwell |
| BHHpM | `907683` | 0 | 0 | 345 | 2 | intact belt | tight dwell |
| BHHpM | `907683` | 1 | 350 | 545 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `907683` | 2 | 550 | 870 | 3 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `907683` | 3 | 875 | 1295 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `907683` | 4 | 1300 | 1495 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `907683` | 5 | 1500 | 1720 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `907683` | 6 | 1725 | 2495 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `907683` | 7 | 2500 | 2820 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `907683` | 8 | 2825 | 3320 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `907683` | 9 | 3325 | 4270 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `907683` | 10 | 4275 | 4795 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `907683` | 11 | 4800 | 4995 | 3 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `927389` | 0 | 0 | 220 | 2 | intact belt | tight dwell |
| BHHpM | `927389` | 1 | 225 | 520 | 2 | intact belt | tight, ends at the boundary |
| BHHpM | `927389` | 2 | 525 | 770 | 1 | one belt break, 2 orientations | deformed, starts after the boundary |
| BHHpM | `927389` | 3 | 775 | 1145 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `927389` | 4 | 1150 | 1545 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `927389` | 5 | 1550 | 1845 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `927389` | 6 | 1850 | 2470 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `927389` | 7 | 2475 | 2995 | 1 | one belt break, 2 orientations | deformed dwell |
| BHHpM | `927389` | 8 | 3000 | 4995 | 0 | belt broken along M5–M0 | outside the annotated transition |
| BMHpH | `135789` | 0 | 0 | 695 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `135789` | 1 | 700 | 895 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `135789` | 2 | 900 | 1220 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `135789` | 3 | 1225 | 3770 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `135789` | 4 | 3775 | 3945 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `135789` | 5 | 3950 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `157923` | 0 | 0 | 1170 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `157923` | 1 | 1175 | 1445 | 4 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `157923` | 2 | 1450 | 2395 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `157923` | 3 | 2400 | 2820 | 0 | loosened single replica, edge M4–M2 | outside the annotated transition |
| BMHpH | `157923` | 4 | 2825 | 3270 | 0 | loosened single replica, edge M4–M2 | outside the annotated transition |
| BMHpH | `157923` | 5 | 3275 | 3920 | 0 | loosened single replica, edge M4–M2 | outside the annotated transition |
| BMHpH | `157923` | 6 | 3925 | 4170 | 0 | loosened single replica, edge M4–M2 | outside the annotated transition |
| BMHpH | `157923` | 7 | 4175 | 4545 | 0 | loosened single replica, edge M4–M2 | outside the annotated transition |
| BMHpH | `157923` | 8 | 4550 | 4695 | 0 | loosened single replica, edge M4–M2 | outside the annotated transition |
| BMHpH | `157923` | 9 | 4700 | 4995 | 0 | loosened single replica, edge M4–M2 | outside the annotated transition |
| BMHpH | `203945` | 0 | 0 | 1145 | 1 | compact cage | tight dwell |
| BMHpH | `203945` | 1 | 1150 | 1570 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `203945` | 2 | 1575 | 2095 | 5 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `203945` | 3 | 2100 | 4995 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `216795` | 0 | 0 | 720 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `216795` | 1 | 725 | 970 | 4 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `216795` | 2 | 975 | 1295 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `216795` | 3 | 1300 | 4995 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `238971` | 0 | 0 | 220 | 1 | compact cage | tight dwell |
| BMHpH | `238971` | 1 | 225 | 720 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `238971` | 2 | 725 | 920 | 5 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `238971` | 3 | 925 | 1120 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `238971` | 4 | 1125 | 4995 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `257803` | 0 | 0 | 720 | 1 | compact cage | tight dwell |
| BMHpH | `257803` | 1 | 725 | 1820 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `257803` | 2 | 1825 | 2245 | 5 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `257803` | 3 | 2250 | 4995 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `278943` | 0 | 0 | 420 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `278943` | 1 | 425 | 570 | 5 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `278943` | 2 | 575 | 1670 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `278943` | 3 | 1675 | 1945 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `278943` | 4 | 1950 | 4995 | 1 | compact cage | outside the annotated transition |
| BMHpH | `309743` | 0 | 0 | 1820 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `309743` | 1 | 1825 | 2570 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `309743` | 2 | 2575 | 2820 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `309743` | 3 | 2825 | 4995 | 1 | compact cage | outside the annotated transition |
| BMHpH | `327545` | 0 | 0 | 695 | 1 | compact cage | tight dwell |
| BMHpH | `327545` | 1 | 700 | 1120 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `327545` | 2 | 1125 | 1220 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `327545` | 3 | 1225 | 1395 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `327545` | 4 | 1400 | 1495 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `327545` | 5 | 1500 | 3270 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `327545` | 6 | 3275 | 3420 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `327545` | 7 | 3425 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `330238` | 0 | 0 | 545 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `330238` | 1 | 550 | 620 | 4 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `330238` | 2 | 625 | 995 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `330238` | 3 | 1000 | 1245 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `330238` | 4 | 1250 | 1370 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `330238` | 5 | 1375 | 1720 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `330238` | 6 | 1725 | 4995 | 1 | compact cage | outside the annotated transition |
| BMHpH | `358729` | 0 | 0 | 420 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `358729` | 1 | 425 | 745 | 5 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `358729` | 2 | 750 | 1095 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `358729` | 3 | 1100 | 4995 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `412897` | 0 | 0 | 645 | 1 | compact cage | tight dwell |
| BMHpH | `412897` | 1 | 650 | 1170 | 1 | compact cage | tight dwell |
| BMHpH | `412897` | 2 | 1175 | 1420 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `412897` | 3 | 1425 | 4995 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `421637` | 0 | 0 | 595 | 1 | compact cage | tight dwell |
| BMHpH | `421637` | 1 | 600 | 1145 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `421637` | 2 | 1150 | 1320 | 5 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `421637` | 3 | 1325 | 1570 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `421637` | 4 | 1575 | 3970 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `421637` | 5 | 3975 | 4395 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `421637` | 6 | 4400 | 4995 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `459847` | 0 | 0 | 295 | 1 | compact cage | tight dwell |
| BMHpH | `459847` | 1 | 300 | 645 | 1 | compact cage | tight dwell |
| BMHpH | `459847` | 2 | 650 | 845 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `459847` | 3 | 850 | 1020 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `459847` | 4 | 1025 | 2370 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `459847` | 5 | 2375 | 2595 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `459847` | 6 | 2600 | 3345 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `459847` | 7 | 3350 | 3695 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `459847` | 8 | 3700 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `463019` | 0 | 0 | 720 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `463019` | 1 | 725 | 1170 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `463019` | 2 | 1175 | 1245 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `463019` | 3 | 1250 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `489101` | 0 | 0 | 520 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `489101` | 1 | 525 | 695 | 5 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `489101` | 2 | 700 | 1045 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `489101` | 3 | 1050 | 4995 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `523409` | 0 | 0 | 1345 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `523409` | 1 | 1350 | 1670 | 4 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `523409` | 2 | 1675 | 4995 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `571893` | 0 | 0 | 745 | 1 | compact cage | tight dwell |
| BMHpH | `571893` | 1 | 750 | 1170 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `571893` | 2 | 1175 | 1370 | 4 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `571893` | 3 | 1375 | 2120 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `571893` | 4 | 2125 | 2670 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `571893` | 5 | 2675 | 4995 | 1 | compact cage | outside the annotated transition |
| BMHpH | `587901` | 0 | 0 | 1070 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `587901` | 1 | 1075 | 1395 | 5 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `587901` | 2 | 1400 | 1895 | 5 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `587901` | 3 | 1900 | 4995 | 1 | compact cage | outside the annotated transition |
| BMHpH | `590243` | 0 | 0 | 720 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `590243` | 1 | 725 | 970 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `590243` | 2 | 975 | 1145 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `590243` | 3 | 1150 | 2045 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `590243` | 4 | 2050 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `639015` | 0 | 0 | 1020 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `639015` | 1 | 1025 | 1195 | 4 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `639015` | 2 | 1200 | 4820 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `639015` | 3 | 4825 | 4995 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `712035` | 0 | 0 | 795 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `712035` | 1 | 800 | 1145 | 2 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `712035` | 2 | 1150 | 1445 | 2 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `712035` | 3 | 1450 | 1645 | 2 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `712035` | 4 | 1650 | 2095 | 2 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `712035` | 5 | 2100 | 2320 | 2 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `712035` | 6 | 2325 | 4995 | 2 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `765987` | 0 | 0 | 845 | 1 | compact cage | tight dwell |
| BMHpH | `765987` | 1 | 850 | 970 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `765987` | 2 | 975 | 1120 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `765987` | 3 | 1125 | 1895 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `765987` | 4 | 1900 | 2220 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `765987` | 5 | 2225 | 2345 | 1 | compact cage | outside the annotated transition |
| BMHpH | `765987` | 6 | 2350 | 4995 | 1 | compact cage | outside the annotated transition |
| BMHpH | `790345` | 0 | 0 | 445 | 1 | compact cage | tight dwell |
| BMHpH | `790345` | 1 | 450 | 720 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `790345` | 2 | 725 | 1245 | 5 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `790345` | 3 | 1250 | 1395 | 1 | compact cage | outside the annotated transition |
| BMHpH | `790345` | 4 | 1400 | 4995 | 1 | compact cage | outside the annotated transition |
| BMHpH | `836421` | 0 | 0 | 845 | 1 | compact cage | tight dwell |
| BMHpH | `836421` | 1 | 850 | 1295 | 1 | compact cage | tight dwell |
| BMHpH | `836421` | 2 | 1300 | 1845 | 1 | compact cage | tight dwell |
| BMHpH | `836421` | 3 | 1850 | 2870 | 1 | compact cage | tight dwell |
| BMHpH | `836421` | 4 | 2875 | 2995 | 1 | compact cage | tight dwell |
| BMHpH | `836421` | 5 | 3000 | 3495 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `836421` | 6 | 3500 | 3845 | 4 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `836421` | 7 | 3850 | 4170 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `836421` | 8 | 4175 | 4995 | 4 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `927389` | 0 | 0 | 1095 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `927389` | 1 | 1100 | 1345 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `927389` | 2 | 1350 | 1645 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `927389` | 3 | 1650 | 1820 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `927389` | 4 | 1825 | 2170 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `927389` | 5 | 2175 | 4995 | 1 | compact cage | outside the annotated transition |
| BMHpH | `932487` | 0 | 0 | 1445 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `932487` | 1 | 1450 | 1845 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `932487` | 2 | 1850 | 2170 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `932487` | 3 | 2175 | 4995 | 1 | compact cage | outside the annotated transition |
| BMHpH | `976915` | 0 | 0 | 820 | 1 | compact cage | tight, ends at the boundary |
| BMHpH | `976915` | 1 | 825 | 1070 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMHpH | `976915` | 2 | 1075 | 1295 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `976915` | 3 | 1300 | 1495 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `976915` | 4 | 1500 | 2695 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpH | `976915` | 5 | 2700 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMHpM | `123465` | 0 | 0 | 2420 | 0 | compact cage | tight dwell |
| BMHpM | `123465` | 1 | 2425 | 2795 | 0 | compact cage | tight dwell |
| BMHpM | `123465` | 2 | 2800 | 3395 | 0 | compact cage | tight dwell |
| BMHpM | `123465` | 3 | 3400 | 3570 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `123465` | 4 | 3575 | 4070 | 4 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `123465` | 5 | 4075 | 4370 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `123465` | 6 | 4375 | 4570 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `123465` | 7 | 4575 | 4720 | 4 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `123465` | 8 | 4725 | 4995 | 0 | compact cage | outside the annotated transition |
| BMHpM | `135789` | 0 | 0 | 2345 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `135789` | 1 | 2350 | 2470 | 6 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `135789` | 2 | 2475 | 3045 | 6 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `135789` | 3 | 3050 | 4995 | 6 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `198437` | 0 | 0 | 1245 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `198437` | 1 | 1250 | 1320 | 3 | intact belt, M5–M3 often open | deformed, starts after the boundary |
| BMHpM | `198437` | 2 | 1325 | 1770 | 3 | intact belt, M5–M3 often open | deformed dwell |
| BMHpM | `198437` | 3 | 1775 | 2045 | 3 | intact belt, M5–M3 often open | deformed dwell |
| BMHpM | `198437` | 4 | 2050 | 2520 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `198437` | 5 | 2525 | 3020 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `198437` | 6 | 3025 | 3295 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `198437` | 7 | 3300 | 3395 | 7 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `198437` | 8 | 3400 | 3995 | 7 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `198437` | 9 | 4000 | 4195 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `198437` | 10 | 4200 | 4620 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `198437` | 11 | 4625 | 4995 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `236715` | 0 | 0 | 945 | 0 | compact cage | tight dwell |
| BMHpM | `236715` | 1 | 950 | 1070 | 0 | compact cage | tight dwell |
| BMHpM | `236715` | 2 | 1075 | 1620 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `236715` | 3 | 1625 | 1995 | 4 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `236715` | 4 | 2000 | 2295 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `236715` | 5 | 2300 | 2595 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `236715` | 6 | 2600 | 4995 | 0 | compact cage | outside the annotated transition |
| BMHpM | `327545` | 0 | 0 | 420 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `327545` | 1 | 425 | 570 | 9 | mostly compact | deformed, starts after the boundary |
| BMHpM | `327545` | 2 | 575 | 870 | 9 | mostly compact | deformed dwell |
| BMHpM | `327545` | 3 | 875 | 2420 | 8 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `327545` | 4 | 2425 | 3720 | 8 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `327545` | 5 | 3725 | 4220 | 8 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `327545` | 6 | 4225 | 4995 | 8 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `367425` | 0 | 0 | 1220 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `367425` | 1 | 1225 | 1720 | 7 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `367425` | 2 | 1725 | 1945 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `367425` | 3 | 1950 | 2445 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `367425` | 4 | 2450 | 2745 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `367425` | 5 | 2750 | 2895 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `367425` | 6 | 2900 | 3170 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `367425` | 7 | 3175 | 3295 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `367425` | 8 | 3300 | 4995 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `478345` | 0 | 0 | 520 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `478345` | 1 | 525 | 870 | 3 | intact belt, M5–M3 often open | deformed, starts after the boundary |
| BMHpM | `478345` | 2 | 875 | 1095 | 3 | intact belt, M5–M3 often open | deformed dwell |
| BMHpM | `478345` | 3 | 1100 | 1295 | 3 | intact belt, M5–M3 often open | deformed dwell |
| BMHpM | `478345` | 4 | 1300 | 1645 | 3 | intact belt, M5–M3 often open | deformed dwell |
| BMHpM | `478345` | 5 | 1650 | 2270 | 3 | intact belt, M5–M3 often open | deformed dwell |
| BMHpM | `478345` | 6 | 2275 | 4995 | 0 | compact cage | outside the annotated transition |
| BMHpM | `523409` | 0 | 0 | 1245 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `523409` | 1 | 1250 | 1895 | 7 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `523409` | 2 | 1900 | 2170 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `523409` | 3 | 2175 | 2395 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `523409` | 4 | 2400 | 2570 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `523409` | 5 | 2575 | 4995 | 0 | compact cage | outside the annotated transition |
| BMHpM | `563849` | 0 | 0 | 820 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `563849` | 1 | 825 | 1070 | 4 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `563849` | 2 | 1075 | 1745 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `563849` | 3 | 1750 | 2220 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `563849` | 4 | 2225 | 2820 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `563849` | 5 | 2825 | 4370 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `563849` | 6 | 4375 | 4995 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `652329` | 0 | 0 | 1370 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `652329` | 1 | 1375 | 2245 | 7 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `652329` | 2 | 2250 | 2470 | 7 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `652329` | 3 | 2475 | 2695 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `652329` | 4 | 2700 | 2895 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `652329` | 5 | 2900 | 3120 | 5 | mostly compact | outside the annotated transition |
| BMHpM | `652329` | 6 | 3125 | 3570 | 7 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `652329` | 7 | 3575 | 3820 | 0 | compact cage | outside the annotated transition |
| BMHpM | `652329` | 8 | 3825 | 4995 | 0 | compact cage | outside the annotated transition |
| BMHpM | `679283` | 0 | 0 | 520 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `679283` | 1 | 525 | 670 | 4 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `679283` | 2 | 675 | 995 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `679283` | 3 | 1000 | 4995 | 4 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `736491` | 0 | 0 | 845 | 0 | compact cage | tight dwell |
| BMHpM | `736491` | 1 | 850 | 1370 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `736491` | 2 | 1375 | 1920 | 5 | mostly compact | deformed, starts after the boundary |
| BMHpM | `736491` | 3 | 1925 | 2395 | 4 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `736491` | 4 | 2400 | 2695 | 0 | compact cage | outside the annotated transition |
| BMHpM | `736491` | 5 | 2700 | 4995 | 0 | compact cage | outside the annotated transition |
| BMHpM | `790345` | 0 | 0 | 1595 | 0 | compact cage | tight dwell |
| BMHpM | `790345` | 1 | 1600 | 1845 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `790345` | 2 | 1850 | 1995 | 1 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `790345` | 3 | 2000 | 2495 | 1 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `790345` | 4 | 2500 | 4995 | 1 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `840361` | 0 | 0 | 595 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `840361` | 1 | 600 | 845 | 3 | intact belt, M5–M3 often open | deformed, starts after the boundary |
| BMHpM | `840361` | 2 | 850 | 1120 | 3 | intact belt, M5–M3 often open | deformed dwell |
| BMHpM | `840361` | 3 | 1125 | 1495 | 2 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `840361` | 4 | 1500 | 1595 | 3 | intact belt, M5–M3 often open | outside the annotated transition |
| BMHpM | `840361` | 5 | 1600 | 2070 | 2 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `840361` | 6 | 2075 | 2370 | 2 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `840361` | 7 | 2375 | 2945 | 2 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `840361` | 8 | 2950 | 3570 | 2 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `840361` | 9 | 3575 | 4245 | 2 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `840361` | 10 | 4250 | 4370 | 3 | intact belt, M5–M3 often open | outside the annotated transition |
| BMHpM | `840361` | 11 | 4375 | 4995 | 0 | compact cage | outside the annotated transition |
| BMHpM | `865731` | 0 | 0 | 145 | 0 | compact cage | tight dwell |
| BMHpM | `865731` | 1 | 150 | 2395 | 0 | compact cage | tight dwell |
| BMHpM | `865731` | 2 | 2400 | 2695 | 0 | compact cage | tight dwell |
| BMHpM | `865731` | 3 | 2700 | 3120 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `865731` | 4 | 3125 | 3370 | 1 | one belt break, 6 orientations | deformed, starts after the boundary |
| BMHpM | `865731` | 5 | 3375 | 4095 | 1 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `865731` | 6 | 4100 | 4220 | 1 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `865731` | 7 | 4225 | 4995 | 1 | one belt break, 6 orientations | deformed dwell |
| BMHpM | `927389` | 0 | 0 | 820 | 0 | compact cage | tight dwell |
| BMHpM | `927389` | 1 | 825 | 1395 | 0 | compact cage | tight dwell |
| BMHpM | `927389` | 2 | 1400 | 1995 | 0 | compact cage | tight, ends at the boundary |
| BMHpM | `927389` | 3 | 2000 | 2120 | 9 | mostly compact | deformed, starts after the boundary |
| BMHpM | `927389` | 4 | 2125 | 2620 | 9 | mostly compact | deformed dwell |
| BMHpM | `927389` | 5 | 2625 | 2870 | 8 | one belt break, 6 orientations | outside the annotated transition |
| BMHpM | `927389` | 6 | 2875 | 4995 | 8 | one belt break, 6 orientations | outside the annotated transition |
| BMMpH | `236715` | 0 | 0 | 2445 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `236715` | 1 | 2450 | 2870 | 2 | intact belt, M1–M2 often open | deformed, starts after the boundary |
| BMMpH | `236715` | 2 | 2875 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpH | `330238` | 0 | 0 | 3095 | 0 | compact cage | tight dwell |
| BMMpH | `330238` | 1 | 3100 | 3770 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `330238` | 2 | 3775 | 4820 | 2 | intact belt, M1–M2 often open | deformed, starts after the boundary |
| BMMpH | `330238` | 3 | 4825 | 4995 | 2 | intact belt, M1–M2 often open | deformed dwell |
| BMMpH | `345477` | 0 | 0 | 520 | 0 | compact cage | tight dwell |
| BMMpH | `345477` | 1 | 525 | 1720 | 0 | compact cage | tight dwell |
| BMMpH | `345477` | 2 | 1725 | 1945 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `345477` | 3 | 1950 | 3070 | 2 | intact belt, M1–M2 often open | deformed, starts after the boundary |
| BMMpH | `345477` | 4 | 3075 | 3145 | 0 | compact cage | outside the annotated transition |
| BMMpH | `345477` | 5 | 3150 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpH | `358729` | 0 | 0 | 1545 | 0 | compact cage | tight dwell |
| BMMpH | `358729` | 1 | 1550 | 2220 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `358729` | 2 | 2225 | 2645 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `358729` | 3 | 2650 | 3970 | 0 | compact cage | outside the annotated transition |
| BMMpH | `358729` | 4 | 3975 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpH | `412897` | 0 | 0 | 720 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `412897` | 1 | 725 | 1270 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `412897` | 2 | 1275 | 1545 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `412897` | 3 | 1550 | 3095 | 0 | compact cage | outside the annotated transition |
| BMMpH | `412897` | 4 | 3100 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpH | `489101` | 0 | 0 | 2520 | 0 | compact cage | tight dwell |
| BMMpH | `489101` | 1 | 2525 | 2845 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `489101` | 2 | 2850 | 4245 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `489101` | 3 | 4250 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpH | `513684` | 0 | 0 | 2845 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `513684` | 1 | 2850 | 3045 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `513684` | 2 | 3050 | 4170 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `513684` | 3 | 4175 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpH | `523409` | 0 | 0 | 1045 | 0 | compact cage | tight dwell |
| BMMpH | `523409` | 1 | 1050 | 1445 | 0 | compact cage | tight dwell |
| BMMpH | `523409` | 2 | 1450 | 4170 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `523409` | 3 | 4175 | 4995 | 2 | intact belt, M1–M2 often open | deformed, starts after the boundary |
| BMMpH | `563849` | 0 | 0 | 2545 | 0 | compact cage | tight dwell |
| BMMpH | `563849` | 1 | 2550 | 2845 | 0 | compact cage | tight dwell |
| BMMpH | `563849` | 2 | 2850 | 3145 | 0 | compact cage | tight dwell |
| BMMpH | `563849` | 3 | 3150 | 3595 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `563849` | 4 | 3600 | 4995 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `590243` | 0 | 0 | 570 | 0 | compact cage | tight dwell |
| BMMpH | `590243` | 1 | 575 | 845 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `590243` | 2 | 850 | 970 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `590243` | 3 | 975 | 1270 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `590243` | 4 | 1275 | 1420 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `590243` | 5 | 1425 | 2220 | 2 | intact belt, M1–M2 often open | outside the annotated transition |
| BMMpH | `590243` | 6 | 2225 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpH | `618705` | 0 | 0 | 1620 | 0 | compact cage | tight dwell |
| BMMpH | `618705` | 1 | 1625 | 3570 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `618705` | 2 | 3575 | 4670 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `618705` | 3 | 4675 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpH | `638933` | 0 | 0 | 1345 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `638933` | 1 | 1350 | 1845 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `638933` | 2 | 1850 | 2120 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `638933` | 3 | 2125 | 4995 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `736491` | 0 | 0 | 2045 | 0 | compact cage | tight dwell |
| BMMpH | `736491` | 1 | 2050 | 2170 | 0 | compact cage | tight dwell |
| BMMpH | `736491` | 2 | 2175 | 2770 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `736491` | 3 | 2775 | 3020 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `736491` | 4 | 3025 | 3445 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `736491` | 5 | 3450 | 4570 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `736491` | 6 | 4575 | 4670 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `736491` | 7 | 4675 | 4995 | 1 | mixed belt, largest edge M2–M3 | deformed dwell |
| BMMpH | `765987` | 0 | 0 | 2670 | 0 | compact cage | tight dwell |
| BMMpH | `765987` | 1 | 2675 | 3470 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `765987` | 2 | 3475 | 3670 | 2 | intact belt, M1–M2 often open | deformed, starts after the boundary |
| BMMpH | `765987` | 3 | 3675 | 4895 | 2 | intact belt, M1–M2 often open | deformed dwell |
| BMMpH | `765987` | 4 | 4900 | 4995 | 2 | intact belt, M1–M2 often open | deformed dwell |
| BMMpH | `836421` | 0 | 0 | 1345 | 0 | compact cage | tight dwell |
| BMMpH | `836421` | 1 | 1350 | 2395 | 0 | compact cage | tight dwell |
| BMMpH | `836421` | 2 | 2400 | 2570 | 0 | compact cage | tight, ends at the boundary |
| BMMpH | `836421` | 3 | 2575 | 3270 | 1 | mixed belt, largest edge M2–M3 | deformed, starts after the boundary |
| BMMpH | `836421` | 4 | 3275 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpM | `135789` | 0 | 0 | 1795 | 0 | compact cage | tight dwell |
| BMMpM | `135789` | 1 | 1800 | 4120 | 0 | compact cage | tight dwell |
| BMMpM | `135789` | 2 | 4125 | 4295 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `135789` | 3 | 4300 | 4995 | 1 | mixed belt, largest edge M3–M1 | deformed, starts after the boundary |
| BMMpM | `198437` | 0 | 0 | 2995 | 0 | compact cage | tight dwell |
| BMMpM | `198437` | 1 | 3000 | 4195 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `198437` | 2 | 4200 | 4995 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `257803_re` | 0 | 0 | 3945 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `257803_re` | 1 | 3950 | 4295 | 2 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `257803_re` | 2 | 4300 | 4720 | 2 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `257803_re` | 3 | 4725 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpM | `278943` | 0 | 0 | 2795 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `278943` | 1 | 2800 | 3120 | 1 | mixed belt, largest edge M3–M1 | deformed, starts after the boundary |
| BMMpM | `278943` | 2 | 3125 | 3420 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `278943` | 3 | 3425 | 4120 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `278943` | 4 | 4125 | 4995 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `309743` | 0 | 0 | 570 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `309743` | 1 | 575 | 1045 | 1 | mixed belt, largest edge M3–M1 | deformed, starts after the boundary |
| BMMpM | `309743` | 2 | 1050 | 2445 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `309743` | 3 | 2450 | 2820 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `309743` | 4 | 2825 | 4420 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `309743` | 5 | 4425 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpM | `345477` | 0 | 0 | 1045 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `345477` | 1 | 1050 | 1245 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `345477` | 2 | 1250 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `412897` | 0 | 0 | 1970 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `412897` | 1 | 1975 | 2420 | 1 | mixed belt, largest edge M3–M1 | deformed, starts after the boundary |
| BMMpM | `412897` | 2 | 2425 | 3320 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `412897` | 3 | 3325 | 4370 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `412897` | 4 | 4375 | 4695 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `412897` | 5 | 4700 | 4995 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `459847` | 0 | 0 | 2995 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `459847` | 1 | 3000 | 3220 | 1 | mixed belt, largest edge M3–M1 | deformed, starts after the boundary |
| BMMpM | `459847` | 2 | 3225 | 3870 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `459847` | 3 | 3875 | 4995 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `478345` | 0 | 0 | 495 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `478345` | 1 | 500 | 1195 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `478345` | 2 | 1200 | 2870 | 3 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `478345` | 3 | 2875 | 3195 | 3 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `478345` | 4 | 3200 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `513684` | 0 | 0 | 420 | 3 | opened cage, 2 orientations | outside the annotated transition |
| BMMpM | `513684` | 1 | 425 | 2145 | 0 | compact cage | tight dwell |
| BMMpM | `513684` | 2 | 2150 | 2520 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `513684` | 3 | 2525 | 3845 | 2 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `513684` | 4 | 3850 | 4170 | 2 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `513684` | 5 | 4175 | 4620 | 3 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `513684` | 6 | 4625 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpM | `639015` | 0 | 0 | 1295 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `639015` | 1 | 1300 | 2220 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `639015` | 2 | 2225 | 4620 | 3 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `639015` | 3 | 4625 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `652329` | 0 | 0 | 1345 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `652329` | 1 | 1350 | 1970 | 2 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `652329` | 2 | 1975 | 3395 | 0 | compact cage | outside the annotated transition |
| BMMpM | `652329` | 3 | 3400 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpM | `712035` | 0 | 0 | 2370 | 0 | compact cage | tight dwell |
| BMMpM | `712035` | 1 | 2375 | 2995 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `712035` | 2 | 3000 | 4020 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `712035` | 3 | 4025 | 4370 | 3 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `712035` | 4 | 4375 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `754021` | 0 | 0 | 1395 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `754021` | 1 | 1400 | 2095 | 2 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `754021` | 2 | 2100 | 2820 | 2 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `754021` | 3 | 2825 | 3945 | 2 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `754021` | 4 | 3950 | 4220 | 2 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `754021` | 5 | 4225 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpM | `790345` | 0 | 0 | 645 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `790345` | 1 | 650 | 995 | 1 | mixed belt, largest edge M3–M1 | deformed, starts after the boundary |
| BMMpM | `790345` | 2 | 1000 | 1445 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `790345` | 3 | 1450 | 2220 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `790345` | 4 | 2225 | 2895 | 1 | mixed belt, largest edge M3–M1 | deformed dwell |
| BMMpM | `790345` | 5 | 2900 | 4995 | 0 | compact cage | outside the annotated transition |
| BMMpM | `840361` | 0 | 0 | 4220 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `840361` | 1 | 4225 | 4995 | 1 | mixed belt, largest edge M3–M1 | deformed, starts after the boundary |
| BMMpM | `874281` | 0 | 0 | 1145 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `874281` | 1 | 1150 | 1470 | 2 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `874281` | 2 | 1475 | 2220 | 2 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `874281` | 3 | 2225 | 4120 | 2 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `874281` | 4 | 4125 | 4995 | 2 | opened cage, 2 orientations | deformed dwell |
| BMMpM | `932487` | 0 | 0 | 4420 | 0 | compact cage | tight, ends at the boundary |
| BMMpM | `932487` | 1 | 4425 | 4720 | 3 | opened cage, 2 orientations | deformed, starts after the boundary |
| BMMpM | `932487` | 2 | 4725 | 4995 | 3 | opened cage, 2 orientations | deformed dwell |

`scripts/list_annotation_replicas.py` writes `output/annotation_replicas/`: `cuts.csv` is every adjacent pair of segments, `replicas.csv` is the 109 runs, `priority.csv` is the six above, and `segments.csv` is the 774 segments.

## 12. Transitions between the selected clusters

Two counts are kept, on the same selected-k labels. Both read `clusters/endpoint/by_k/k_XX/` in the own-elbow directory (`OWN_ELBOW_ENDPOINT_DIRS`: the `endpoint_changepoints_matched_*` folders, `endpoint_changepoints_g1a_BMHpH`, and `endpoint_changepoints_g1b_BMMpM`). The matrix sitting next to the stored clustering, outside `by_k`, is the fixed cut written with that directory. For BHHpH that cut is k = 5 and for BMHpM it is k = 5; the selected cuts are 4 and 10. A transition quoted from the root file is a different partition.

**Snapshot frequency.** `scripts/transition_frequencies.py` paints each segment onto the 1 ps motif frames. A gap of at most 5 ps is filled with the previous cluster, so a changepoint is one 1 ps step; a wider hole is not crossed. Consecutive frames with Δframe = 1 are counted, and the counts are scaled so one panel sums to 1,000. That unit is events per nanosecond of trajectory, the same unit as Murata's transition diagrams. The scaling does not make the arrows an equilibrium rate. The loop on a node is time spent in the cluster. An arrow is a cluster change. `docs/figures/transition_cluster_flows.png` draws a change only when it is at least 0.01 per ns. `docs/figures/transition_clusters.png` is the same table as a heatmap. Node text is the Figure 4b tick.

**Segment count.** `state_transition_matrix.csv` and `trajectory_state_paths.csv` in the selected-k folder count one step each time a segment is followed by the next segment. The diagonal is a changepoint whose two segments received the same label. The off-diagonal integers match the snapshot `count` column in `output/transition_frequencies/transition_frequencies.csv` for all six cubes. `docs/figures/transition_segment_flows.png` draws every count of at least 1. The time printed in each box is the mean observed dwell: neighboring segments with the same label are joined, and the dwell runs from the first `start_frame` through 5 ps after the last `end_frame`. A stay that reaches the end of the 5 ns trajectory is included at that observed length, so the mean sits above the median when a state is rarely left.

The two pictures share their arrows. They do not share their loops. On BHHpH at k = 4 the intact belt continues into the same label 129 times, and the cube spends 327 per ns there, in that scaled unit.

The flow is out of equilibrium. On the segment count, BMMpM leaves the compact cage 20 times and returns 9, and BHHpM leaves the intact belt 53 times and returns 16. Every run starts compact and empty, so a departure that has not come back by 5 ns is counted in one direction only. These are 5 ns relaxation counts, not equilibrium rates. The first segment is the compact cage in 44 of the 51 BMMpM runs and the intact belt in 49 of the 50 BHHpM runs. A first segment that is already open can only add returns, and the departures still exceed the returns. The manuscript's section 3.7 makes no kinetic claim from these arrows. The apo-frame shares in section 7, the iodide occupancies in section 10, and Murata's populations are occupancies of the same window.

**The hub an edge enters.** Two clean edges do not follow each other. In BHHpH the clean edges are cluster 0 (M5–M0) and cluster 1 (M0–M4), and both cells of that pair are 0. The 29 segment pairs that join one of those edges to the remaining belt-break state all have cluster 3 on one side: 2 and 5 with M5–M0, 6 and 16 with M0–M4, in 21 of the 50 runs. Cluster 3 is the mixed belt whose largest edge is M4–M2, and 49% of its segment frames have an intact majority. That belt is the hub. The intact belt exchanges another 29 steps with the same two edges (5 + 16 and 3 + 5). One run visits both clean edges, and the segments between them are the intact belt and then cluster 3. In the four cubes with equatorial methyls the state an opened edge enters is the compact cage. Of the steps that leave an opened edge, 16 of 23 in BMHpM, 18 of 22 in BMHpH, 7 of 9 in BMMpM and 8 of 9 in BMMpH land on it. A step from one opened edge to another is absent in BMHpM, occurs 3 times in BMHpH, and occurs once between BMMpM's two opened orientations. BHHpM has neither a compact cage nor this mixed-belt hub: belt-break clusters 0 and 1 neighbor each other 4 times, and the usual partner is the intact belt. With equatorial methyls the intermediate is the compact cage. Without them, in BHHpH, it is this partly open belt.

**Murata's diagrams, all frames.** The published panels count every 1 ps snapshot of these same 5 ns runs, including frames with a guest, so the comparison uses `guest_filter = all`. The integers are in his per-nanosecond unit and are relaxation counts of the same window. For 1₆ and 2₆ the recount follows the published arrows. The L1 distance to the published integers is 38 and 42, and the label changes are 14.6 against 16 per ns and 31.5 against 34. For 3₆ the same arrows are present and the L1 distance is 356. All label changes run at 99 per ns against the published 82, and the C2 ↔ "other" pair alone is about 22 per ns in each direction against 5, because the third pole distance sits near 6.5 Å and the label recrosses inside one cluster. Apo frames move the 1₆ and 2₆ panels away from the figure (L1 77 and 131) and leave 3₆ about where it was. `docs/figures/transition_metastructures.png` is the all-frame recount for BMMpM, BMHpM, and BHHpM. Cluster changes are much rarer than these label flips, because A, B, and C2 flicker inside one Ward cluster.

**Iodide on the same graph.** A 20 ps iodide dwell from `output/guest_event_cotiming/guest_dwells.csv` is placed in the cluster that contains its frame. The box then reads occupancy and the entries and exits that begin in that state (`32%  +2−0`). The percentage is the share of that cluster's frames with iodide inside over the 5 ns window, a relaxation occupancy of the same kind as section 10. An entry or exit within 50 ps of a change is the purple count drawn on that arrow. Each cube is its own panel under `docs/figures/iodine_flows/`: `segment_{CUBE}.png` is the segment count and `cluster_{CUBE}.png` is the snapshot rate. The tables are `output/transition_frequencies/iodine_on_states.csv` and `iodine_on_changes.csv`.

On BMHpM the six belt-break orientations sit in a row, left to right 6 (M0–M4), 7 (M4–M2), 8 (M2–M3), 1 (M3–M1), 2 (M1–M5) and 4 (M5–M0). The other four states stand in a column whose midpoint lines up with that row: 0 compact cage, 3 intact belt, 5 mostly compact and 9 mostly compact. A blue arrow points toward larger x, or upward when the two states share an x. Orange is the return. A horizontal run leaves the vertical middle of its column box and turns at a right angle onto the row. The purple count sits on the arrow it belongs to. Four changes carry one. M5–M0 → mostly compact (cluster 5) has 2, compact cage → M3–M1 has 1, M5–M0 → compact cage has 1, and mostly compact (cluster 9) → compact cage has 1. Occupancy is highest on the compact cage (32%, two entries and no exit) and on M2–M3 (34%, four entries and one exit). M0–M4 has 16 occupied frames and no 20 ps entry.

![BMHpM segment-to-segment changes with iodide](figures/iodine_flows/segment_BMHpM.png)

Segment-to-segment changes for BMHpM at the selected k = 10. The integer on an arrow is the number of times one segment is followed by the next. The number on the left of a box is how many segments continue in that label, and the time in the box is the mean dwell. Purple in the box is the iodide occupancy and the 20 ps entries (+) and exits (−) begun in that state. A purple number on an arrow counts those events within 50 ps of that change: 2 on M5–M0 → mostly compact (cluster 5), 1 on compact cage → M3–M1, 1 on M5–M0 → compact cage, and 1 on mostly compact (cluster 9) → compact cage.

![BMHpM cluster changes per nanosecond with iodide](figures/iodine_flows/cluster_BMHpM.png)

Cluster changes per nanosecond for the same BMHpM states and the same iodide marks. An arrow is drawn at 0.01 per ns or above. The number on the left of a box is time spent in that cluster, in the same per-nanosecond unit as the arrows. Purple in the box and on the arrows is read as in the segment panel.

**What to open.** `scripts/recommend_transition_inspection.py` does not use a belt edge or a Murata label. A handoff is written when the site pairs in `structure_markers.csv` differ between the two clusters, the clusters are not symmetry copies of one deformation (same `family_id`, more than one orientation), and that ordered pair occurs at most three times. The run writes `output/transition_inspection/`: 15 marked clusters, a typical segment and the longest segment of each, 35 handoffs, and 42 trajectories. The first handoff is BMMpM `238971_mdcrd_v`, the only change between the two clusters that carry site pairs. BMHpH `840361_mdcrd_v` enters its marked cluster at frame 975, and `571893_mdcrd_v` leaves it.

## 13. Atom-level metastructures

Murata draws each metastructure as the cage with particular cation–π contacts open and, in C2, one d1 stretched. This section names those contacts in all six cubes, so the three pole-hydrogen cubes get the same description as 1₆, 2₆ and 3₆. It uses the 1 ps motif pass (six pole cation–π, six equatorial cation–π, six d1 and six d2 distances per frame), reads the selected-k clusters and their changes from section 12 in the same terms, and then asks which endpoint site pairs carry the contacts. Frames are apo (`n_guest_inside_cavity` < 1) unless stated. The run that loses a monomer, BMHpH `563849`, is left out as in section 2.

Notation: π Ma>Mb is the pole cation–π from monomer a's pole pyridinium (Py⁺) to monomer b's phenylene (Ph); πeq Mc>Mb is the equatorial one, from c's equatorial Py⁺ to b's Ph; d1 Mi–Mj is the edge from i's R2 to j's R3. A pole or equatorial contact is open at 6.5 Å or more and a d1 long at 7.0 Å or more, Murata's thresholds.

### Every contact named from one belt edge

Each Ph is a sandwich. On one face sits the pole Py⁺ of a neighbour on its own pole, on the other the equatorial Py⁺ of its R3 partner, the monomer across one belt edge. A belt edge therefore has one pole contact donated from each end, one Ph under a pole neighbour's Py⁺ at each end, and one equatorial cation–π across it. Every motif file of every cube carries the same locked pairs, and six relabellings of the monomers keep every pole and belt contact with its direction: the identity, the two threefold turns (M0→M1→M2 with M3→M4→M5, and back), the pole swap M0↔M3, M1↔M4, M2↔M5, and the swap combined with each turn. No relabelling other than the identity leaves any contact in place. A frame with one long d1 therefore has exactly one relabelling that moves that edge to M0 R2 – M4 R3, and there every contact has a fixed role:

| Name | Contact after relabelling | Role |
|---|---|---|
| E0 | d1 M0–M4 | the edge; M0 is its R2 end, M4 its R3 end |
| P4 | π M4>M5 | R3-end donor: M4's pole Py⁺ on M5's Ph |
| P0 | π M0>M1 | R2-end donor: M0's pole Py⁺ on M1's Ph |
| P3 | π M3>M4 | R3-end acceptor: M4's Ph under M3's pole Py⁺ |
| P2 | π M2>M0 | R2-end acceptor: M0's Ph under M2's pole Py⁺ |
| P1, P5 | π M1>M2, π M5>M3 | the contact of each pole that touches neither end |
| Q2 | πeq M4>M0 | across the edge: M4's equatorial Py⁺ on M0's Ph |
| E4, E5 | d1 M4–M2, d1 M5–M0 | the neighbouring edges through M4 and through M0 |

A frame with no long d1, or with several, takes the relabelling that gives its open contacts the earliest names, in the order E0, E4, E5, E2, E1, E3 for d1 and P4, P0, P3, P2, P5, P1 for pole contacts. A single open contact (B) is therefore always P4, and two open contacts that are the donors of one edge are always P0 and P4. A pattern lists the long d1, the open pole contacts and the open equatorial contacts in this frame: `E0 / P0 P4 / -` is a long edge with both of its donors open. In the BMH cubes the equatorial methyl is R3 (hull site S7 is R3 CH3, S2 the R2 aryl ring), so the R3 end of an edge is its methylated end. The BMM cubes carry a methyl at both ends, the BHH cubes at neither.

### The metastructures, contact by contact

![Atom-level metastructures](figures/atomic_metastructures.png)

Each panel is one Murata class of one cube, averaged over its apo frames after relabelling. The belt is unrolled, pole-1 monomers (blue) on top and pole-2 monomers (orange) below, in belt order; M1 is drawn again at the right end (dashed) so the edge M3–M1 closes the ring. M0 and M4, outlined, are the R2 and R3 ends of the edge at the centre. Lines are d1 edges, purple when long. Arcs are pole cation–π, drawn Py⁺ → Ph and red when open. Dots are the equatorial cation–π across each edge. Numbers are the open or long share of the class frames, printed from 15%. Each panel title gives the class share of the cube's apo frames, and the line below gives the most common pattern.

| Apo frames, % of the class | BMMpM (1₆) | BMHpM (2₆) | BHHpM (3₆) | BMMpH | BMHpH | BHHpH |
|---|---:|---:|---:|---:|---:|---:|
| C2: R2-end donor open (P0; P4 is open in ≥ 99.7%) | 100 | 99.9 | 63.7 | 100 | 99.8 | 90.5 |
| C2: R3-end acceptor open (P3) | 0 | 0 | 35.0 | 0 | 0.1 | 8.1 |
| C2: equatorial cation–π across the edge open (Q2) | 1.1 | 0.7 | 26.9 | 0 | 0.6 | 8.4 |
| C1: the two donors of one edge (P0 P4) | 100 | 99.3 | 82.0 | 100 | 79.9 | 76.0 |
| C1: both pole contacts of one monomer (P3 P4) | 0 | 0.7 | 8.1 | 0 | 19.8 | 12.9 |
| B: the donor's edge already long (E0) | 2.8 | 34.0 | 35.3 | 1.0 | 27.0 | 22.5 |

The rows come from `class_profile.csv` and the patterns below from `patterns.csv`. Counting the frames with iodide inside as well moves no open share in any class by more than 8 points (`guest_filter = all`).

**C2 is one structure wherever the equator carries a methyl.** In BMMpM, BMHpM, BMMpH and BMHpH, 98.6–100% of C2 frames are `E0 / P0 P4 / -`. Each end monomer has let go of the Ph it covers on its own pole, M0's Py⁺ off M1's Ph and M4's Py⁺ off M5's Ph, one contact on each pole. Nothing else opens. The R3-end acceptor stays closed, and so does the equatorial cation–π across the stretched edge (at most 1.1% open): M4's equatorial Py⁺ stays on M0's Ph while their R2 and R3 move apart. The edge opens as a hinge about that stacked pair. That is what C2 is in 1₆ and 2₆, and BMHpH and BMMpH have the same structure.

**C1 is mostly that pair before d1 reaches 7.0 Å.** In 1₆, 2₆ and BMMpH, 99.3–100% of C1 frames have the two donors of one edge open, and in BMHpH 79.9%. The rest of BMHpH's C1 (19.8%) is both pole contacts of one monomer, its Py⁺ off the next Ph and its Ph out from under the previous Py⁺: one monomer lifted off its pole while the belt holds. 2₆ shows that pair in 0.7% of its C1. Both are single runs. 99.3% of BMHpH's apo frames with a monomer off its pole and the belt intact come from the loosened replica `157923` (section 8), and 99.4% of 2₆'s from run `652329`. Without `157923`, these frames are 0.01% of BMHpH's apo frames, against 0.16% in 2₆.

**B is one donor, and in 2₆ and BMHpH it often already holds a long edge.** A single open contact is P4 by construction. 34.0% of 2₆'s B frames and 27.0% of BMHpH's have that donor's edge long with the other donor closed, against 2.8% in 1₆ and 1.0% in BMMpH. Murata's labels count the R2-end donor opening and closing on such an edge as B ↔ C2. In the per-frame recount of section 12 (all frames), B → C2 and C2 → B run at 5.2 and 5.1 per ns in 2₆ and at 4.4 and 4.4 in BMHpH, against 1.3 for C1 → C2 in both. In 1₆ the route into C2 is through C1: C1 → C2 is 0.9 per ns and B → C2 0.3.

**Without equatorial methyls a second structure appears: the R3-end monomer off its pole.** In BHHpM, 59.9% of C2 frames are the hinge, 22.0% are `E0 / P3 P4 / Q2` and 10.8% `E0 / P3 P4 / -`. In those, the R2-end donor is closed and M4 has lost both of its pole contacts; in two thirds of them its equatorial Py⁺ has also slid off M0's Ph. BHHpH has the same two patterns in 4.5% and 3.1% of its C2 frames, and the hinge in 85.6%. Murata's "other" class in these cubes (30.7% of BHHpM's apo frames, 35.8% of BHHpH's) is mainly the same peeled edge with the R2-end donor open as well. Over all their "other" frames the R3-end acceptor is open in 79.7% and 68.3%, the equatorial cation–π across the edge in 50.1% and 37.7%, and P1, the far contact of the R2-end pole, in 25.5% and 50.3%. The most common pattern is `E0 / P0 P3 P4`, with or without Q2: 49.0% of BHHpM's "other" frames and 29.1% of BHHpH's. This is the opening of three or more pole contacts from section 7, placed on the edge.

**"Other" in the methylated cubes is two neighbouring edges.** It is at most 1.7% of their apo frames. In BMMpM, BMHpM and BMMpH, 56.8–97.2% of it is `E0 E4 / P2 P4 / -`: edges M0–M4 and M4–M2 both long, with two pole contacts open, M4's donor, which serves both edges, and M2's, the R3-end donor of M4–M2. 78% of BMHpH's "other" frames come from the loosened replica `157923` (section 8).

### The order at one edge

The order comes from switches rather than labels. Each pole and equatorial cation–π is followed with hysteresis: open once it reaches 6.5 Å, closed again only below 5.0 Å. d1 is long from 7.0 Å and short again below 5.5 Å. A d1 switch is kept when no other edge is long at that frame and the edge spends at least 20 ps in its old state and 20 ps in its new one. The long-d1 stretch is the time the edge then stays long (after an opening) or has been long (before a closing). Each kept switch is relabelled to its own edge, and for every contact the script records its state at the switch and how far its nearest switch is (`edge_events.csv`). A contact takes part in a stretch if it is open at some frame of it; the order and timing in `edge_event_order.csv` (`pct_open_in_episode`, lag quantiles) and `edge_event_paths.csv` count only those.

![Edge donors around each d1 switch](figures/atomic_edge_order.png)

Panel (a) places the opening of each donor relative to the d1 crossing, one dot per kept opening in which that donor is open while the edge is long, with medians as bars. Panels (b) and (c) give the order of the two donors and d1 on opening and on closing.

| Single-edge d1 switches, ≥ 20 ps on each side | BMMpM (1₆) | BMHpM (2₆) | BHHpM (3₆) | BMMpH | BMHpH | BHHpH |
|---|---:|---:|---:|---:|---:|---:|
| Openings (runs) | 33 (19) | 71 (43) | 80 (45) | 5 (4) | 57 (39) | 68 (42) |
| R3-end donor already open (%) | 100 | 100 | 92.5 | 100 | 98.2 | 100 |
| its median lead (ps) | 221 | 169 | 123 | 788 | 173 | 160 |
| R2-end donor already open (%) | 52 | 31 | 59 | 40 | 42 | 71 |
| R2-end donor open at some point of the stretch (%) | 67 | 63 | 79 | 40 | 68 | 81 |
| its median time from the crossing (ps) | −122 | +2 | −77 | −90 | −35 | −192 |
| R3-end donor first, or alone (%) | 85 | 89 | 64 | 100 | 84 | 53 |
| Closings (runs) | 20 (11) | 48 (23) | 43 (20) | 3 (2) | 38 (24) | 36 (22) |
| R3-end donor still open when d1 falls below 5.5 Å (%) | 95 | 100 | 93 | 100 | 100 | 100 |
| its median delay (ps) | 165 | 357 | 133 | 233 | 259 | 148 |
| R2-end donor never open in the stretch (%) | 40 | 42 | 35 | 100 | 50 | 22 |
| R2-end donor closed first, then d1 (%) | 15 | 38 | 9 | 0 | 11 | 6 |
| d1 shortened with both donors open (%) | 40 | 21 | 49 | 0 | 39 | 72 |

The R3-end donor holds every stretched edge. It is already open when d1 crosses 7.0 Å in 92–100% of openings, a median 123–221 ps earlier (788 ps over BMMpH's five), and still open when d1 falls below 5.5 Å in 93–100% of closings, closing a median 133–357 ps later. The R2-end donor is open at the crossing in 31–71% of openings and at some point of the stretch in 63–81% (two of BMMpH's five). In the rest the edge stretches and relaxes on the R3-end donor alone, and those stretches are short: among openings with at least 100 ps on each side (1–35 per cube), the R2-end donor opens during 89–100% of them. When it opens, it does so close to the crossing in 2₆ (median +2 ps) and BMHpH (−35 ps), and earlier in 1₆ (−122 ps) and the BHH cubes (−77 and −192 ps).

The order of the two donors is sharpest with equatorial methyls and weakest without them. In 1₆, 2₆ and BMHpH the R3-end donor opens first, or alone, in 84–89% of openings (all five in BMMpH); in 3₆ in 64% and in BHHpH in 53%, so there either end can start. With 100 ps on each side these are 89% (1₆), 96% (2₆) and 73% (BMHpH), against 46% (3₆) and 48% (BHHpH). Closing is not opening in reverse. Only in 2₆ does the R2-end donor usually close before d1 shortens (38% of closings, against 21% with both donors still open). In the other cubes d1 shortens first with both donors open (39–72%), or the R2-end donor was never open in the stretch (22–50%); BHHpH shortens d1 first in 72% of its closings. Where the R3-end monomer peels off its pole in the BHH cubes, it does so after the hinge: the R3-end acceptor is open at the crossing in 10.0% (3₆) and 4.4% (BHHpH) of openings, and opens during 60% and 37% of the stretches, a median 281 and 628 ps after the crossing. The equatorial cation–π across the edge is closed at the crossing in 92.5–100% of openings in every cube. It opens at some point of 35–56% of the stretches, a median 67–665 ps after the crossing, but briefly in the methylated cubes, where it is open in at most 1.1% of C2 frames.

### Cluster changes, read as contacts

For every change between selected-k clusters (the segment boundaries of section 12, with gaps of up to 5 ps filled), `change_contacts.csv` gives the share of frames in which each contact is open over the 100 ps before and the 100 ps after the boundary. A contact that moves by 20 points or more names the change. The counts are those of section 12. The tables list the changes seen at least three times that move a contact, before → after; every change is in the file.

**BMHpM (2₆), against the published diagram.**

| Change (count) | Contact open, % before → after | What it is |
|---|---|---|
| compact cage → 3 intact belt (16) | π M5>M3 3 → 32 | R3-end donor of M1–M5 |
| 3 intact belt → 2 M1–M5 (8) | d1 M1–M5 38 → 97 | that edge |
| 3 intact belt → compact cage (9) | π M5>M3 48 → 4 | the donor closes |
| compact cage → 9 mostly compact (12) | π M3>M4 8 → 29 | R3-end donor of M2–M3 |
| 9 mostly compact → 8 M2–M3 (6) | π M3>M4 75 → 100, π M2>M0 6 → 32, d1 M2–M3 19 → 89 | both donors and the edge |
| 9 mostly compact → compact cage (6) | π M3>M4 54 → 2 | the donor closes |
| compact cage → 5 mostly compact (9) | π M4>M5 11 → 35 | R3-end donor of M0–M4 |
| 5 mostly compact → 6 M0–M4 (3) | π M4>M5 45 → 98, d1 M0–M4 9 → 88 | donor and edge |
| compact cage → 4 M5–M0 (7) | π M0>M1 13 → 66 | R3-end donor of M5–M0 |
| 4 M5–M0 → compact cage (6) | π M0>M1 71 → 19 | the donor closes |
| compact cage → 1 M3–M1 (9) | π M1>M2 41 → 90, d1 M3–M1 2 → 44 | R3-end donor of M3–M1 and the edge |
| 1 M3–M1 → compact cage (3) | d1 M3–M1 87 → 25, πeq M1>M3 37 → 0 | the edge and the equatorial cation–π across it |
| 7 M4–M2 → compact cage (7) | π M2>M0 54 → 1 | R3-end donor of M4–M2 closes |

The three small intact clusters of 2₆ are its B states, each with one R3-end donor open: π M5>M3 in 61% of cluster 3's frames, π M3>M4 in 47% of cluster 9's, π M4>M5 in 40% of cluster 5's. Each is entered from the compact cage as that donor opens. Clusters 3 and 9 return to it as the donor closes; cluster 5's seven returns move no contact by 20 points. When cluster 3 or 9 goes on to a belt-break cluster, it is almost always the edge whose R3-end donor it holds: M1–M5 in 8 of 9 changes from cluster 3, M2–M3 in 6 of 7 from cluster 9. Cluster 5 is mixed (M0–M4 3, M5–M0 2, M4–M2 2, M3–M1 1). M5–M0 and M3–M1 are also entered straight from the compact cage with their R3-end donor opening in the same window. The compact cage → M4–M2 change (11) moves no contact by 20 points; cluster 7 is only 44% C2, and its edge stretches later, inside the cluster. Read this way, the segment flow of 2₆ is Murata's A → B → C2 path, with B split by which donor is open.

**BMHpH.** The selected cut has no intact B cluster. The compact cage changes straight into the four belt-break clusters, and the contact that moves is the edge's R3-end donor:

| Change (count) | Contact open, % before → after | What it is |
|---|---|---|
| compact cage → 3 M3–M1 (12) | π M1>M2 5 → 62, π M3>M4 0 → 29 | R3-end and R2-end donors of M3–M1 |
| compact cage → 4 M1–M5 (18) | π M5>M3 1 → 37 | R3-end donor of M1–M5 (R2-end donor of M5–M0) |
| compact cage → 5 M0–M4 (15) | π M4>M5 0 → 23 | R3-end donor of M0–M4 (R2-end donor of M4–M2) |
| 3 M3–M1 → compact cage (6) | π M1>M2 86 → 31 | the donor closes |
| 4 M1–M5 → compact cage (7) | π M0>M1 26 → 1 | R3-end donor of M5–M0 closes |
| 5 M0–M4 → compact cage (5) | π M4>M5 30 → 0 | the donor closes |

The fourth edge cluster, M2–M3, is entered from the compact cage twice, with its R3-end donor π M3>M4 4 → 65.

**BMMpH.** The compact cage changes into the mixed belt (13 changes) with both donors of M2–M3 opening together, π M2>M0 0 → 27 and π M3>M4 1 → 27, and into the intact belt (11) with one pole-1 donor, π M1>M2 0 → 35. The returns close them: π M2>M0 24 → 0 (8 changes) and π M1>M2 55 → 1 (5).

**BHHpH.** The changes that stretch an edge open both of its donors, and the R2-end donor moves as much as the R3-end donor. Intact belt → 0 M5–M0 (16) opens π M5>M3 28 → 58 (R2-end) and π M0>M1 31 → 51 (R3-end) with d1 M5–M0 3 → 32. 3 M4–M2 → 1 M0–M4 (16) opens π M4>M5 58 → 81 (R3-end) with d1 M0–M4 20 → 72; cluster 3 often already has that donor open. 3 → 0 M5–M0 (5) stretches d1 M5–M0 1 → 48. The busiest pair, intact belt ↔ cluster 3 (34 and 30 changes), moves no contact by 20 points; the largest moves are π M1>M2 18 → 34 and π M2>M0 22 → 32. Both clusters have every pole contact open in 12–56% of their frames, so this change is a shift in how many donors are open, not one contact.

### What each cluster is, contact by contact

![Open share of every contact per cluster](figures/atomic_cluster_contacts.png)

Each row is a selected-k cluster (all frames, in the Figure 4b order); columns are the six pole cation–π, the six equatorial cation–π and the six d1, coloured by the share of the cluster's frames in which that contact is open or long. The numbers are in `cluster_contacts.csv`, and each cluster's patterns in `cluster_patterns.csv`. For the three unpublished cubes:

- **BMHpH.** Cluster 1, the compact cage, is 96% A. Clusters 2 (M2–M3) and 3 (M3–M1) are the hinge on one edge: d1 long in 92% and 83% of their frames, the R3-end donor open in 98% (π M3>M4) and 97% (π M1>M2), and the R2-end donor in 80% (π M2>M0) and 83% (π M3>M4). The two clusters share M3's pole Py⁺ (π M3>M4), which is the R3-end donor of M2–M3 and the R2-end donor of M3–M1. Clusters 5 and 4 each hold one pole Py⁺ off, π M4>M5 in 88% of cluster 5's frames and π M5>M3 in 78% of cluster 4's. That Py⁺ is the R3-end donor of one edge and the R2-end donor of the next, so the hinge sits on either: in cluster 5, M0–M4 is long in 47% and M4–M2 in 31%, and in cluster 4, M1–M5 in 40% and M5–M0 in 32%. The two opened-cage structures of section 7, {3, 2} and {5, 4}, are thus one monomer's pole Py⁺ off with a hinge on one or the other of its edges. The hinge does not move between those two edges. Of the 72 steps from one single-edge stretch of at least 20 ps to the next in BMHpH, 68 return to the same edge and 4 reach a neighbouring edge. The pairing comes from the cut. At k = 10, BMHpH has one cluster per edge, with a second edge long in at most 2.8% of frames, plus B-like clusters, as 2₆ does. At k = 6, 2₆ also has a two-edge cluster around one pole Py⁺, M0's: M0–M4 is long in 44.6% of its frames and M5–M0 in 28.2%. Cluster 0, the single replica `157923`, has the whole of pole 1 open (π M1>M2 100%, π M2>M0 94%, π M0>M1 84%) and π M3>M4 in 59% of its frames.
- **BMMpH.** Cluster 0, the compact cage, is 99% A. The mixed belt, cluster 1, has both donors of M2–M3 open (π M3>M4 58%, π M2>M0 49%) but d1 M2–M3 long in only 19%: it is the M2–M3 hinge mostly before the edge stretches (B 66%, C1 9%, C2 18%). The intact belt, cluster 2, is 85% B, with one pole-1 donor open: π M1>M2 (44%), the R3-end donor of M3–M1, or π M0>M1 (38%), that of M5–M0.
- **BHHpH.** No cluster is mostly A. The intact belt, cluster 2, is A 30%, B 34% and C1 31%, with each pole contact open in 12–23% of its frames: single donors and donor pairs in every orientation. Clusters 0 (M5–M0) and 1 (M0–M4) are hinges that also peel. In cluster 0 both donors are open (π M0>M1 79%, π M5>M3 75%) with the R3-end acceptor π M2>M0 (47%) and the equatorial cation–π across the edge, πeq M0>M5 (16%). In cluster 1 the donors are π M4>M5 (73%) and π M0>M1 (66%), with π M3>M4 (58%), π M1>M2 (46%) and πeq M4>M0 (20%), and the opposite edge M3–M1 is long in 23%. Cluster 3, the hub of section 12, has every pole contact open in 20–56% of its frames and M4–M2 long in 31%.

### Which endpoint site pairs carry the contacts

The hull sites are named by the atoms they contain (`site_roles.csv`):

| Cube | S0 | S1 | S2 | S3 | S4 | S5 | S6 | S7 |
|---|---|---|---|---|---|---|---|---|
| BHHpH | Py-eq ring | N-CH3 (Py-eq) | R2 aryl ring | Ph ring | R1 aryl ring | Py-pole ring | N-CH3 (Py-pole) | R3 aryl ring |
| BHHpM | Py-eq ring | N-CH3 (Py-eq) | R2 aryl ring | Ph ring | R1 CH3 | Py-pole ring | N-CH3 (Py-pole) | R3 aryl ring |
| BMHpH | Py-eq ring | N-CH3 (Py-eq) | R2 aryl ring | Ph ring | R1 aryl ring | Py-pole ring | N-CH3 (Py-pole) | R3 CH3 |
| BMHpM | Py-eq ring | N-CH3 (Py-eq) | R2 aryl ring | Ph ring | R1 CH3 | Py-pole ring | N-CH3 (Py-pole) | R3 CH3 |
| BMMpH | Py-eq ring | N-CH3 (Py-eq) | Ph ring | R1 aryl ring | Py-pole ring | N-CH3 (Py-pole) | R2 CH3 | R3 CH3 |
| BMMpM | Py-eq ring | N-CH3 (Py-eq) | Ph ring | R1 CH3 | Py-pole ring | N-CH3 (Py-pole) | R2 CH3 | R3 CH3 |

The 960 site pairs already contain the cation–π contacts. Over the 5 ps endpoint frames (`endpoint_contact_r.csv`, Pearson r of each site pair with each motif distance at the same frame), every pole cation–π follows the Py-pole ring – Ph ring pair of the same two monomers at r = 0.986–0.997 (0.92–0.99 in BMMpH, where the contacts rarely open). Every equatorial cation–π follows its Py-eq ring – Ph ring pair at r = 0.96–1.00 in the BHH cubes and 0.92–0.96 in the others. d1 is carried by the R2–R3 site pair only where both are aryl rings: r = 0.95–0.99 in BHHpM and BHHpH. With R3 a methyl carbon the R2–R3 pair gives r = 0.74–0.89 in the BMH cubes. There the best pair is often the R3-end monomer's R2 aryl ring and the Ph its donor releases (d1 M0–M4 against M4 R2 aryl ring – M5 Ph ring: r = −0.89 in 2₆, −0.90 in BMHpH). In the BMM cubes the R2 CH3 – R3 CH3 pair gives r = 0.24–0.78 (1₆) and 0.11–0.48 (BMMpH, where the standard deviation of d1 is only 0.23–0.52 Å per edge).

For each cluster, `marker_contacts.csv` takes the three site pairs with the largest η² at the selected k (`endpoint_pair_cluster_correlation.csv` under `by_k/k_XX/`) and adds the two motif contacts each one follows best. For the three unpublished cubes and the 2₆ check:

| Cube, cluster | Site pair, direction in the cluster | η² | Follows (r) |
|---|---|---:|---|
| BMHpH 5 M0–M4 | M4 Py-pole ring – M5 R2 aryl ring, longer | 0.84 | π M4>M5 (+0.96) |
| | M4 Py-pole ring – M5 N-CH3 (Py-eq), longer | 0.84 | π M4>M5 (+0.87) |
| | M0 R2 aryl ring – M5 Ph ring, shorter | 0.84 | π M4>M5 (−0.89) |
| BMHpH 4 M1–M5 | M1 R2 aryl ring – M3 Ph ring, shorter | 0.80 | π M5>M3 (−0.84) |
| | M1 Ph ring – M3 Ph ring, shorter | 0.78 | π M5>M3 (−0.82) |
| BMHpH 3 M3–M1 | M2 Ph ring – M3 Ph ring, shorter | 0.82 | π M1>M2 (−0.91) |
| | M1 N-CH3 (Py-pole) – M2 Ph ring, longer | 0.81 | π M1>M2 (+0.96) |
| BMHpH 2 M2–M3 | M2 R2 aryl ring – M3 R3 CH3, longer | 0.78 | d1 M2–M3 (+0.74) |
| | M3 Py-eq ring – M4 Ph ring, shorter | 0.75 | π M3>M4 (−0.75) |
| BMMpH 1 mixed belt | M0 R2 CH3 – M3 R3 CH3, longer | 0.60 | d1 M2–M3 (+0.49) |
| | M3 R3 CH3 – M4 Py-eq ring, longer | 0.57 | d2 M2–M3 (+0.63), π M3>M4 (+0.62) |
| BMMpH 2 intact belt | M1 Ph ring – M5 Ph ring, shorter | 0.43 | π M0>M1 (−0.63) |
| BHHpH 0 M5–M0 | M1 Ph ring – M4 R2 aryl ring, shorter | 0.73 | d1 M5–M0 (−0.83) |
| | M1 Ph ring – M2 Py-eq ring, shorter | 0.69 | d1 M5–M0 (−0.75), π M0>M1 (−0.58) |
| BHHpH 1 M0–M4 | M2 Ph ring – M5 Ph ring, shorter | 0.78 | d1 M0–M4 (−0.55), π M4>M5 (−0.54) |
| | M2 R1 aryl ring – M5 Ph ring, shorter | 0.74 | π M4>M5 (−0.61) |
| BHHpH 2 intact belt | M1 Ph ring – M5 R2 aryl ring, longer | 0.32 | π M0>M1 (−0.80) |
| BMHpM 6 M0–M4 | M0 R2 aryl ring – M4 R3 CH3, longer | 0.92 | d1 M0–M4 (+0.85) |
| | M4 R2 aryl ring – M5 Ph ring, shorter | 0.86 | d1 M0–M4 (−0.89), π M4>M5 (−0.84) |

A belt-break cluster is marked by its R3-end donor or by the Ph that donor releases. When M4's pole Py⁺ leaves M5's Ph (π M4>M5, the R3-end donor of M0–M4), the Py-pole – M5 pairs lengthen and M5's Ph moves toward M0's R2 aryl ring (BMHpH 5) or toward M2 (BHHpH 1). When M1's leaves M2's Ph (M3–M1), M2's Ph moves onto M3's Ph (BMHpH 3). When M5's leaves M3's Ph (M1–M5), M3's Ph moves toward M1 (BMHpH 4), and when M0's leaves M1's Ph (M5–M0), M1's Ph moves toward M2's Py-eq ring and M4's R2 aryl ring (BHHpH 0). These are the same-pole, equatorial and opposite markers of section 7: in BMHpH cluster 5, the same-pole M4–M5 pairs that lengthen and the equatorial M0–M5 pairs that shorten both follow π M4>M5 (|r| = 0.87–0.96). The pairs that rank highest are often the released Ph and its new neighbours rather than the Py-pole – Ph pair itself; both are among the 960 site pairs, which enter only after clustering (section 1). In BMMpH, where d1 barely moves, the mixed-belt markers are the R3 methyl of M3 moving away from M4 and from M0, following π M3>M4 and d1 M2–M3 at r = 0.49–0.63. The compact clusters (BMHpH 1, BMMpH 0) and BHHpH's hub, cluster 3, have weak markers (η² at most 0.51) with no contact above |r| = 0.7.

### The three unpublished cubes

- **BMHpH** follows 2₆ at the atom level. Its C2 is the hinge (99.8%): both edge donors open, the equatorial cation–π across the edge kept. Its B is the R3-end donor, with the edge already long in 27.0% of B frames, and B ↔ C2 (4.4 per ns each way) outruns C1 → C2 (1.3). The R3-end donor opens first, or alone, in 84% of single-edge openings and is still open when the edge closes in all 38 closings. It differs from 2₆ in timing, not in structure: every contact state has the share it has in 2₆, but the first pole contact to open from an empty closed cage opens 1.6 times less often and stays open alone twice as long (next subsection). The monomer off its pole in 19.8% of its C1 is one run, and the pairing of hinges in its selected cut comes from the cut.
- **BMMpH** has the hinge of 1₆ (C2 and C1 both 100% the same donor pair), but rarely: C2 is 1.2% of apo frames (10.4% in 1₆), seen in 3 of 50 runs against 19, and only five single-edge openings in 50 runs last 20 ps. From the empty closed cage its first pole contact opens 2.6 times less often than 1₆'s. Its mixed-belt cluster is the M2–M3 hinge mostly before the edge stretches, and its intact-belt cluster is a single pole-1 donor.
- **BHHpH** has two structures on a broken edge, like 3₆: the hinge (85.6% of C2) and the R3-end monomer off its pole, often with the equatorial cation–π across the edge open. Its large "other" share (35.8%) is mostly that peeled edge with both donors open; the R3-end acceptor is open in 68.3% of those frames. Peeling is rarer than in 3₆ (8.1% of C2 against 35.0%; present in 20 runs against 34). A first pole contact that opens from an empty closed cage closes again alone in 33% of openings, against 62% in 3₆. Without methyls the two donors open in either order (R3-end first, or alone, in 53%), and d1 shortens with both donors still open in 72% of closings.

### What a pole H changes, and which analysis shows it

The three unpublished cubes differ from their published partners only in R1, the pole substituent: BMMpH from 1₆, BMHpH from 2₆, BHHpH from 3₆. `scripts/pole_h_contrasts.py` compares each pair in contact states that split Murata's classes by where the open pole contacts sit (`pole_contact_states` in `src/ChangepointAnalysis/atomic_contacts.py`). Any two contacts of one pole share a monomer, so two open on one pole means a monomer has let go of both of its pole neighbours.

| State | Open pole contacts | Long d1 | Murata class |
|---|---|---|---|
| closed | none | none | A |
| one open | one | none | B |
| half hinge | one | one | B |
| one per pole | one on each pole | none | C1 |
| hinge | one on each pole | one | C2 |
| lifted | two or more on one pole | none | C1 or "other" |
| peel | two or more on one pole, none on the other | one | C2 or "other" |
| hinge + peel | two or more on one pole, one on the other | one | "other" |
| both poles lifted | two or more on each pole | one | "other" |
| two long | any | two or more | "other" |

Each difference is tested two ways. The first pools frames over runs, with a 95% interval from 2,000 resamplings of runs. The second compares the per-run values (50 per cube, fewer for a rate whose denominator is empty in some runs) with a two-sided Mann–Whitney test. A first opening is a pole contact that turns open after a frame in which every pole contact is closed and no d1 is long, using the hysteresis paths of the event analysis above. It lasts while it is the only open contact. An edge break is a frame where a d1 turns long after a frame with none long, and a repair is the reverse. Openings, breaks and repairs are counted from apo frames, like the state shares. In the BMH and BHH pairs the pole-H cube holds the iodide far longer (section 10): the median BMHpH and BHHpH run has it inside in 47% and 53% of its frames, against 0.3% and 0.8% in 2₆ and 3₆ (p = 0.001 and 5 × 10⁻⁴); BMMpH and 1₆ do not differ (p = 0.87). A closed cage with the iodide inside rarely opens: 0.09 and 0.30 first openings per ns in BMHpH and 2₆, against 2.4 and 3.7 when empty. BMHpH spends 67,123 frames closed around the iodide and 2₆ 32,835, so over all frames BMHpH opens 2.4 times less often than 2₆, and over empty frames 1.6 times. A lifted Py⁺ goes as far in every cube. Its centroid leaves a stack 3.7–4.2 Å above the Ph centroid (class A medians per contact, `class_profile.csv`). While it is the only open contact it sits a median 6.3–6.5 Å away and reaches 7.1–7.6 Å, with no pole-H difference (per-run p ≥ 0.06). The pole-H differences are in how long a lifted Py⁺ stays off and which contact opens next, not in how far it moves.

| State (% of apo frames) or event from an empty cage | 1₆ | BMMpH | 2₆ | BMHpH | 3₆ | BHHpH |
|---|---:|---:|---:|---:|---:|---:|
| closed | 78.3 | **91.2** | 44.7 | 43.7 | 7.5 | 5.8 |
| one open | 8.6 | 7.1 | 9.2 | 8.5 | 10.3 | 8.4 |
| half hinge | 0.25 | 0.07† | 4.7 | **3.1** | 4.3 | **2.4** |
| one per pole | 2.3 | **0.4** | 1.7 | 2.5 | 5.0 | 8.7† |
| hinge | 10.4 | **1.2** | 39.1 | 39.9 | 26.3 | 34.5 |
| lifted | 0.0 | 0 | 0.2 | 0.8\* | 2.1 | 6.1 |
| peel | 0 | 0 | 0.0 | 0.2\* | 14.3 | **3.2** |
| hinge + peel | 0.0 | 0.0 | 0.0 | 0.3\* | 19.3 | 17.9 |
| both poles lifted | 0 | 0 | 0 | 0.0 | 2.2 | 7.5† |
| two long | 0.2 | 0.05 | 0.4 | 1.0\* | 8.6 | 5.6 |
| first openings per ns of empty closed cage | 0.74 | **0.29** | 3.73 | **2.40** | 24.9 | 18.1 |
| median time open alone (ps) | 20 | 29 | 11 | **23** | 10 | 12 |
| median farthest Py⁺–Ph distance while open alone (Å) | 7.46 | 7.60 | 7.15 | 7.31 | 7.09 | 7.30 |
| first openings that close alone (%) | 74.8 | 83.1 | 68.8 | 63.1 | 61.7 | **32.7** |
| first openings joined next by the edge partner donor (%) | 22.9 | 15.3 | 23.5 | 29.8 | 23.4 | **39.3** |
| edge breaks per ns of intact belt | 0.46 | **0.19** | 1.44 | 1.34 | 4.72 | 3.47 |
| edge repairs per ns of broken belt | 3.1 | 12.6 | 1.28 | 1.10 | 1.11 | 1.00 |

Bold: the pole-H cube differs from its partner by both tests (interval excludes zero and p < 0.05). †: the pooled interval excludes zero but the per-run test does not (p = 0.39, 0.33 and 0.73), so the excess comes from a minority of runs. \*: mostly one run (`157923`, section 8; 67–100% of those frames). Dropping the runs that keep a whole pole open (below) keeps every bold entry except BMHpH's half hinge, whose pooled interval then reaches zero (−3.0 to +0.1).

None of the three cubes has a contact state that its partner lacks. Each changes how often and how fast the same states are reached, and each in a different way:

- **BMMpH locks its belt.** From the empty closed cage the first pole contact opens 2.6 times less often than in 1₆, and a belt edge starts to break 2.5 times less often. Its few breaks are brief. Among the runs with a broken edge, the median repair rate is 155 per ns of broken belt against 5 in 1₆ (14 and 20 runs, p = 7 × 10⁻⁵). The pooled rate does not differ, because one run, `638933`, holds 87% of BMMpH's broken-belt frames. Two donors open together in 0.4% of frames (2.3% in 1₆) and the hinge in 1.2% (10.4%). Murata's shares already show this (A 91.2% against 78.3%).
- **BMHpH runs slower at the same populations.** Every state has the share it has in 2₆, so neither Murata's classes nor a count of states tells the two apart. From the empty closed cage the first pole contact opens 1.6 times less often (2.40 against 3.73 per ns) and stays open alone twice as long (median 23 against 11 ps; per-run medians 27 and 14 ps, p = 0.002). The exchange between closed and one open is slower in both directions at unchanged populations. The belt edges break and repair at 2₆'s rates (1.34 against 1.44 and 1.10 against 1.28 per ns), so the slowing sits in the pole contacts, not the belt. An edge is also long with only one donor open less often (half hinge 3.1% against 4.7%).
- **BHHpH keeps an opened donor open and rarely peels.** Its class shares are close to 3₆'s, but the content of C2 differs. The peel, in which the R3-end monomer has let go of both its pole neighbours while the other pole stays closed, is 3.2% of apo frames against 14.3%, in 20 runs against 34 (p = 2 × 10⁻⁴). So 35% of 3₆'s C2 is peel and 8% of BHHpH's. From an empty cage a first opening closes again alone in 33% of openings against 62% (per-run medians 0% and 50%, p = 2 × 10⁻⁵), and the edge's partner donor opens next in 39% against 23% (p = 0.02). The other next contacts are also more frequent: the partner donor of the other edge the first Py⁺ serves (15% against 10%), the far contact on the other pole (7.5% against 2.6%) and a second contact on its own pole (4.7% against 1.7%). The rate of first openings per ns of closed empty cage does not differ significantly (18.1 against 24.9, p = 0.06), and neither do the edge break and repair rates. Where BHHpH has more open contacts than 3₆, they sit on both poles (both poles lifted 7.5% against 2.2%) or the belt stays intact (one per pole 8.7% against 5.0%); both excesses come from part of the runs.

**What the clustering found, and what it did not.** The changepoint and Ward steps never see Murata's distances (section 1). Where their states differ between two partners cut at the same k, they found the difference on their own.

- **BHHpH and 3₆ are the one pair cut at the same k (4 and 4).** Their fourth state differs. In 3₆ it is a third belt-break orientation, in 10 runs: M4–M2 is long in 54% of its frames, and 24% are peel. In BHHpH it is the partly open hub of section 12, visited in 38 runs. The belt is intact in 56% of its frames, with one or more pole contacts open in 50%. It holds 57% of the cube's lifted frames, from 19 runs, none contributing more than 18%. BHHpH's intact belt is also looser than 3₆'s: closed in 30% of its frames against 47%, and one per pole in 30% against 12%. A cage whose opened donors do not close again would spend time in such partly open states, which fits the run-by-run result on first openings. The clustering does not separate the peel from the hinge: in both cubes they share the belt-break clusters, with peel in 14–24% of 3₆'s and 3–4% of BHHpH's.
- **BMMpH against 1₆ (k = 3 and 4).** At either k, 1₆ has a belt-break cluster (d1 long in 34–46% of its frames) and BMMpH has none; at k = 4 BMMpH splits its intact belt instead. This agrees with the contacts and with Murata's shares and adds nothing beyond them.
- **BMHpH against 2₆ (k = 6 and 10).** At k = 10 the two cuts look alike (one cluster per edge, B-like clusters, a compact cage), and at k = 6 both pair edges around one pole Py⁺. The differences between their selected cuts come from the cut, not the cube. The hinge does not hop between neighbouring edges in any cube. Of the steps from one single-edge stretch of at least 20 ps to the next, at most 9 per cube reach a neighbouring edge, none in the BMM cubes; in BMHpH, 68 of 72 return to the same edge. BMHpH's slower timing leaves no trace in a clustering of states.
- **Runs that loosen.** A whole pole open (all three of its contacts) in at least 10% of a run happens in three runs, all pole-H: BMHpH `157923` (43% of its frames) and BHHpH `563849` (61%) and `874281` (25%). No pole-methyl run does; in 3₆ the most is 3.5% of a run. Three of 150 against none of 150 is suggestive, not significant (one-sided Fisher p = 0.12). Without seeing Rg or the contacts, the clustering isolates two of them: `157923` from k = 2 and `874281` from k = 6 (section 8). It never isolates `563849`, whose belt stays intact while a monomer is off its pole in 72% of its frames; those frames fall in the intact-belt cluster.

The pole substituent therefore gives each unpublished cube its own behaviour, as changed rates and lifetimes of states the partners share rather than as new metastructures. The largest difference lies outside the contact states: BMHpH and BHHpH hold the iodide for about half of a typical run, and their partners almost never. On its own, the clustering points to one of the cage behaviours, BHHpH's partly open hub at the same k as 3₆, and to two of the three loosened pole-H runs. BMHpH's slower timing and BHHpH's rarer peel are seen only by reading the contacts frame by frame. BMMpH's locked belt is already in Murata's shares, and the occupancy is read directly from the guest count.

`scripts/pole_h_contrasts.py` writes `output/pole_h_contrasts/`:

- `per_run.csv`: frames per state, first openings, edge breaks and repairs, and the window after each stretch closes, per run;
- `contact_states.csv`: share of apo and all frames per state;
- `contrasts.csv`: every statistic, pooled with its interval and per run with its p, with and without the whole-pole runs;
- `first_donor_fates.csv`: one row per first opening, with its dwell and how far its Py⁺ moves;
- `edge_steps.csv`: one row per pair of consecutive single-edge stretches;
- `cluster_states.csv`: states per cluster at the selected k and at the partner's k;
- `whole_pole_runs.csv`: runs with a whole pole open, joined with the isolation record of section 8.

`scripts/atomic_contacts.py` writes `output/atomic_contacts/`: `patterns.csv` and `class_profile.csv` (Murata classes and the one-long-d1 group, apo and all frames), `cluster_contacts.csv` and `cluster_patterns.csv` (selected-k clusters), `edge_events.csv`, `edge_event_order.csv` and `edge_event_paths.csv` (d1 switches at 20 and 100 ps), `change_contacts.csv` (cluster changes), `site_roles.csv`, `endpoint_contact_r.csv` (960 site pairs × 24 motif distances) and `marker_contacts.csv`. `scripts/plot_atomic_contacts.py` draws `docs/figures/atomic_metastructures.png`, `atomic_edge_order.png` and `atomic_cluster_contacts.png`.

## Reproducibility

From a folder of trajectories, one script per cube writes GSA features, GSA and endpoint changepoints (own-elbow folders, Ward k = 2…15), and motif RMSD, then runs the catalog on every cube already clustered under `--output-root`. The catalog does not re-detect changepoints or refit Ward. After all six cubes have been processed that way, a catalog-only call is enough:

```powershell
python scripts/run_metastable_pipeline.py `
    --cube BHHpH `
    --topology traj/BHHpH_ca.prmtop `
    --trajectories "traj/BHHpH_*_mdcrd_v.trj"
# …repeat for BHHpM, BMHpH, BMHpM, BMMpH, BMMpM…

python scripts/run_metastable_pipeline.py --output-root output
```

The same catalog is the MDChat skill `run_metastable_pipeline`. Stage scripts below are the breakdown used for the numbers in this note; they call the same library functions.

| Step in this note | Script | Main output |
|---|---|---|
| All (from trajectories or existing clusters) | `scripts/run_metastable_pipeline.py` | GSA features, own-elbow endpoint dirs, motif RMSD, then the catalog folders below |
| 2–3 | `scripts/cluster_changepoint_segments.py`, `scripts/compare_endpoint_cluster_k.py --chemical-scan --max-top-replica-share 0.5`, `scripts/select_physical_k.py` | `output/endpoint_cluster_chemical_k_own_elbow_replica_aware/`, `output/endpoint_cluster_physical_k_own_elbow/physical_k_selected.csv`, and `clusters/endpoint/by_k/` under each own-elbow directory |
| 4 | `scripts/describe_endpoint_clusters.py`, `scripts/rank_endpoint_pairs_at_k.py`, `scripts/rank_metastable_structures.py` | `output/endpoint_cluster_profiles/`, `output/endpoint_pair_ranking_physical_k/`, `output/metastable_structures_physical_k/` (`all_cluster_symmetry.csv`, `families_ranked.csv`, `by_cube/{CUBE}.csv`) |
| 5 | `scripts/compute_murata_motif_rmsd.py`, `scripts/compare_to_murata_metastructures.py`, `scripts/categorize_cluster_mixtures.py`, `scripts/correlate_site_pairs_to_d1.py` | `output/{CUBE}_motif_rmsd/`, `output/murata_g5_own_elbow_physical_k/`, `output/metastable_structures_physical_k/segment_belt.csv`, `docs/figures/si/site_pair_d1_r_{CUBE}.csv` |
| 7 | `scripts/categorize_cluster_mixtures.py --min-share 0`, `scripts/summarize_metastable_structures.py` | `output/metastable_structures_physical_k/min_share_0/`, `structures_summary.csv`, `structure_markers.csv` |
| 7, Figure 3c | `scripts/plot_conformational_landscape.py` | `output/conformational_landscape_figure/broken_belt_poles.csv`, `docs/figures/figure3_conformational_landscape.png` |
| 8 | `scripts/detect_replica_outliers.py`, `scripts/audit_cluster_replicas.py --min-top-share 0.5` | `output/replica_outliers/`, `output/cluster_replica_audit_physical_k/` |
| 9 (D3) | `scripts/check_merge_dilution.py --cube BMHpH --k 6 --clusters 1 2 3 4 5 --belt-crosscheck`; calibration with `--clusters` set to all labels of each cube; `scripts/bootstrap_core_match.py --cube BMHpH --k 6 --clusters 2 3 4 5` | `output/endpoint_cluster_validation_physical_k/merge_dilution/bmhph_listed/`, `.../all_pairs/{CUBE}/`, `.../core_bootstrap/` |
| 9 | `scripts/check_cage_symmetry.py`, `scripts/validate_endpoint_clusters.py --own-elbow` | `output/endpoint_cluster_validation_physical_k/` (D1 under `symmetry/`; apo-only under `apo_only/`) |
| 10 | `scripts/guest_event_cotiming.py`, `scripts/compare_guest_cage_geometry.py`, `scripts/guest_entry_geometry_response.py` | `output/guest_event_cotiming/`, `output/guest_cage_geometry/` |
| 11 | `scripts/list_annotation_replicas.py` | `output/annotation_replicas/` (`replicas.csv`, `segments.csv`, `priority.csv`, `cuts.csv`) |
| 12 | `scripts/transition_frequencies.py`, `scripts/plot_transition_frequencies.py`, `scripts/recommend_transition_inspection.py` | `output/transition_frequencies/`, `docs/figures/transition_*.png`, `docs/figures/iodine_flows/`, `output/transition_inspection/` |
| 13 | `scripts/atomic_contacts.py`, `scripts/plot_atomic_contacts.py`, `scripts/pole_h_contrasts.py` | `output/atomic_contacts/`, `docs/figures/atomic_*.png`, `output/pole_h_contrasts/` |

The k scan and selection come first (or as the first stages of `scripts/run_metastable_pipeline.py`):

```powershell
python scripts/compare_endpoint_cluster_k.py --own-elbow --chemical-scan --chemical-k-max 15 --max-top-replica-share 0.5 --out-dir output/endpoint_cluster_chemical_k_own_elbow_replica_aware
python scripts/select_physical_k.py --own-elbow --chem-dir output/endpoint_cluster_chemical_k_own_elbow_replica_aware
```

`select_physical_k.py` copies Murata NMI into its table only as an evaluation column, from `chemical_k_murata_nmi_by_k.csv` in `--chem-dir` (NMI per k does not depend on the gate).

`rank_metastable_structures.py` computes the merge correlations itself, over every cluster of each cube, from the 960 site-pair segment means (`all_cluster_symmetry.csv`). It does not read `symmetry_profile_correlation.csv` from the profile folders. Those folders still supply `cluster_motif_profile.csv`. Three extra folders were written with an explicit cluster list so the subset pair ranking includes the half-broken BMHpM cluster 7 and the non-compact clusters of BMMpH and BMMpM; they are not required for the merge:

```powershell
python scripts/describe_endpoint_clusters.py --own-elbow --cube BHHpH --k 4
python scripts/describe_endpoint_clusters.py --own-elbow --cube BHHpM --k 4
python scripts/describe_endpoint_clusters.py --own-elbow --cube BMHpH --k 6
python scripts/describe_endpoint_clusters.py --own-elbow --cube BMHpM --k 10
python scripts/describe_endpoint_clusters.py --own-elbow --cube BMHpM --k 10 --clusters 1 2 4 6 7 8 --out-dir output/endpoint_cluster_profiles/BMHpM_k10_all_edges
python scripts/describe_endpoint_clusters.py --own-elbow --cube BMMpM --k 4
python scripts/describe_endpoint_clusters.py --own-elbow --cube BMMpM --k 4 --clusters 1 2 3 --out-dir output/endpoint_cluster_profiles/BMMpM_k04_noncompact
python scripts/describe_endpoint_clusters.py --own-elbow --cube BMMpH --k 3 --clusters 1 2 --out-dir output/endpoint_cluster_profiles/BMMpH_k03_noncompact
```

Then:

```powershell
python scripts/rank_metastable_structures.py
python scripts/categorize_cluster_mixtures.py
python scripts/categorize_cluster_mixtures.py --min-share 0 --out-dir output/metastable_structures_physical_k/min_share_0
python scripts/summarize_metastable_structures.py
python scripts/plot_conformational_landscape.py
python scripts/correlate_site_pairs_to_d1.py
python scripts/audit_cluster_replicas.py --own-elbow --k-selected output/endpoint_cluster_physical_k_own_elbow/physical_k_selected.csv --min-top-share 0.5 --out-dir output/cluster_replica_audit_physical_k
python scripts/detect_replica_outliers.py
python scripts/check_merge_dilution.py --cube BMHpH --k 6 --clusters 1 2 3 4 5 --belt-crosscheck --out-dir output/endpoint_cluster_validation_physical_k/merge_dilution/bmhph_listed
python scripts/bootstrap_core_match.py --cube BMHpH --k 6 --clusters 2 3 4 5
python scripts/check_cage_symmetry.py --cube BHHpM --topology traj/BHHpM_ca.prmtop --trajectory traj/BHHpM_109345_mdcrd_v.trj
python scripts/check_cage_symmetry.py --cube BMHpM --topology traj/BMHpM_ca.prmtop --trajectory traj/BMHpM_109345_mdcrd_v.trj
python scripts/check_cage_symmetry.py --cube BMMpM --topology traj/BMMpM_ca.prmtop --trajectory traj/BMMpM_891249_mdcrd_v.trj
python scripts/validate_endpoint_clusters.py --own-elbow --k-selected output/endpoint_cluster_physical_k_own_elbow/physical_k_selected.csv
python scripts/validate_endpoint_clusters.py --own-elbow --apo-only --out-dir output/endpoint_cluster_validation_physical_k/apo_only
python scripts/guest_event_cotiming.py --min-dwell 20 50
python scripts/compare_guest_cage_geometry.py
python scripts/guest_entry_geometry_response.py
python scripts/list_annotation_replicas.py
python scripts/transition_frequencies.py
python scripts/plot_transition_frequencies.py
python scripts/recommend_transition_inspection.py
python scripts/atomic_contacts.py
python scripts/plot_atomic_contacts.py
python scripts/pole_h_contrasts.py
python -m pytest tests/test_metastable_catalog.py tests/test_physical_k.py tests/test_cluster_attribution.py tests/test_cluster_replicas.py tests/test_cluster_validation.py tests/test_guest_events.py tests/test_atomic_contacts.py -q --disable-warnings
```

`rank_metastable_structures.py` writes `clusters_ranked.csv`, `families_ranked.csv`, `all_cluster_symmetry.csv`, and `by_cube/{CUBE}.csv`. `--copy-r` (default 0.95) is the correlation in section 4. `categorize_cluster_mixtures.py` is the mapping in section 5. `--min-share` (default 5) is the reporting floor for `segment_belt.csv`. In that file, `pct_2_poles = 80` means 80% of the frames in that belt mode belong to segments whose majority pole count is two. It is not the fraction of individual frames with two open contacts. `belt_inside_cluster.csv` is the frame-level count, with `median_dwell_ps` and the fraction of frames that sit in runs of at least 20 ps. `cluster_mixture.csv` has one row per cluster. The column `n_categories_ge_5pct` counts belt categories at `--min-share`.

`summarize_metastable_structures.py` writes the section 7 numbers: `structures_summary.csv` has one row per structure (share, orientations, segments, replicas as the union over the structure's clusters, the Murata label mix, the segment-majority shares and the pole count inside broken and intact segments), and `structure_markers.csv` maps each cube's top site pairs onto structures with the relation of the two monomers. `plot_conformational_landscape.py` reads the same `min_share_0/segment_belt.csv` and pools those broken-belt pole counts by frame into one row per cube, `output/conformational_landscape_figure/broken_belt_poles.csv`, drawn as panel (c) of `docs/figures/figure3_conformational_landscape.png`. The section 7 tables are the per-structure rows; the 48.5% and 29.6% bars are that pool. `correlate_site_pairs_to_d1.py` is the continuous-d1 comparison in section 5: three site pairs per cluster, Pearson r of segment means against the six equatorial d1 edges.

Helpers live in `src/ChangepointAnalysis/metastable_catalog.py`. The tests cover the orientation merge, the post-hoc names, the belt and pole labels, the dwell split, and the monomer-pair relations used for markers. They do not read `output/`. `tests/test_physical_k.py` covers the replica share used by the gate, and `tests/test_cluster_replicas.py` the isolation sweep of section 8. Section 9's distance, two-population test, hold-out coverage and merge checks are in `src/ChangepointAnalysis/cluster_validation.py` and `tests/test_cluster_validation.py`. Section 13's contact pairs, the six relabellings, the edge-relative names, the hysteresis switches, the chemical names of the hull sites, and the contact states, first openings and single-edge stretches of the pole-H comparison are in `src/ChangepointAnalysis/atomic_contacts.py`. `tests/test_atomic_contacts.py` checks that every relabelling moves every contact, that the canonical pattern does not depend on the input labelling, that the roles of a second edge come out right, the hysteresis, that each contact state comes from its own frame, that the contact that follows a first opening is named from that opening, and that a second long edge ends a stretch. `scripts/atomic_contacts.py` needs the cube topologies under `traj/` only for `site_roles.csv`, the chemical names and the markers; `--skip-endpoint` leaves that part out.

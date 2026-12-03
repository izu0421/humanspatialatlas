# Proximity statistics in a 7,620-sample human spatial atlas detect contact-dependent signalling, and AlphaFold3 co-folding replaces them for orphan GPCR deorphanisation

## Abstract

Spatial transcriptomics has been widely adopted to infer cell-cell communication, on the
premise that two interacting molecules are measured near one another. The premise has not
been tested at the scale of the available corpus, in part because curating that corpus by
hand is prohibitive. Here we present a human spatial transcriptomics atlas assembled by a
pipeline of agents, comprising 7,620 samples from 1,476 datasets across eleven assay
platforms, and use it to measure what a spatial proximity statistic detects. Across
four annotated interaction classes the statistic separates annotated pairs from
prevalence-matched decoys at a median area under the receiver operating characteristic
curve (AUROC) of 0.615. The signal tracks physical interaction range: collagen and
integrin adhesion reaches a median maximum z of 6.37 and interferon signalling 0.67, and
for canonical ligand-receptor pairs spatial information improves on protein abundance
alone by 0.0075 AUROC (95% CI -0.010 to 0.026). Recurrence of a candidate partner across tissues, the statistic
most directly applicable to deorphanisation, reaches AUROC 0.524 and identifies no partner
for any of 78 orphan receptors at a false discovery rate of 5%. We
therefore evaluated co-folding. Holding the multiple sequence alignment fixed and varying
only the folding engine, AlphaFold3 exceeds RoseTTAFold2-PPI by 0.079 AUROC (95% CI 0.048
to 0.110) while a nine-fold deeper alignment contributes nothing, and the ranking of the
two engines reverses beyond 104 decoys per positive. An independent interaction database
corroborates the benchmark labels on 99.40% of 1,987 pairs. Applying co-folding to 5,000
candidate partners for 75 orphan receptors, a 0.5 cut on interface confidence carries no
specificity for small-molecule candidates: 12 of 22 metabolite partners reach it against
every receptor tested, where no protein partner of 690 does. Calibrated instead on 256
folds of 16 ligands against 16 receptors with known cognate ligands, interface pTM ranks
the cognate ligand first for 10 of them (AUROC 0.951, 95% CI 0.902 to 0.985) and places the
orphan metabolite folds on the known-negative distribution. A counter-screen on the one
molecule two orphan receptors both reached supports neither pair, and an evidence gate that
rejects a partner with no cytosolic surface modelled against the cytoplasmic face proves
not to discriminate, rejecting 61% of known binders, and with it removed 18 of 63 triaged
candidates are confirmed, 17 of them at low confidence. These results delimit the contribution of spatial transcriptomics to
interaction inference and define the conditions under which co-folding can replace it.

## Main

Cell-cell communication underlies tissue homeostasis, and its dysregulation contributes to
most human disease. Spatial transcriptomics resolves transcript abundance in situ, and a
large family of methods now infers communication from it by testing whether a ligand and
its receptor are expressed closer together than chance allows. The outputs of these methods
are increasingly reported as evidence of interaction.

Whether spatial proximity supports that interpretation depends on quantities that have not
been measured at corpus scale. A proximity statistic can only resolve an interaction whose
partners are co-measured, which bounds it by the physical range over which the interaction
acts and by the resolution of the assay. It is also sensitive to abundance, since two
frequently detected genes are near one another by construction. Establishing the size of
these effects requires a harmonised corpus substantially larger than any single study, and
the curation burden of assembling one has limited such analyses.

Protein structure prediction offers an orthogonal line of evidence. AlphaFold3 and
RoseTTAFold2-PPI both score candidate protein-protein interactions from sequence, and the
published comparison between them reports that RoseTTAFold2-PPI discriminates true
interactions more accurately at the prevalence of a proteome-wide screen. That comparison
supplied the two engines with different multiple sequence alignments, so the contribution
of the engine and of the alignment cannot be separated from it.

Here we assemble a human spatial transcriptomics atlas by agent, quantify what a proximity
statistic measures within it, and evaluate co-folding as the alternative for orphan
receptor deorphanisation. We report the engine comparison with the alignment held fixed,
validate the benchmark labels against an independent source, and apply the resulting
pipeline to a screen of 5,000 candidate partners.

## Results

### An agent pipeline assembles 7,620 human spatial transcriptomics samples from 19 public archives and eleven assay platforms

We constructed the atlas as a sequence of seven agents, each with a fixed contract
(Figure 1a). The harvest agent searches fourteen lanes covering public archives, vendor
catalogues and the literature, and returned 4,419 candidate datasets. The fate of each is
accounted for in Figure 1b. A curation agent assigns each candidate one
verdict: 953 were not spatial or not human, 327 were under
restricted access and 631 held raw data only, and 634 await processing. The remaining 1,874
datasets hold 11,667 samples. Fetching retrieved their expression matrices and coordinates,
49,125 files in all, and standardisation materialises seven source formats into a single
`.h5ad` schema. Most samples that are lost are lost here: 2,623 are deposited in a format
the standardiser does not recognise, 1,636 of them GeoMx region-of-interest files, 1,032
have no recoverable coordinates and 220 fail to materialise. Harmonisation reconciles
observation fields, count conventions and coordinate units; annotation applies
organ-specific CellTypist models and labels 1,452 of the 1,576 samples at cell resolution
with 136 cell types; and review checks every materialised file against the schema, with 70
samples quarantined as not human, simulated or carrying coordinates unrelated to
expression. The atlas comprises the 7,620 samples that remain, from 1,476 datasets in 19
archives. The pipeline is re-runnable end to end, so a new deposit enters the atlas without
manual intervention.

Two systematic defects dominated assembly and are not visible in any summary statistic.
Coordinate units are not standardised across platforms: Visium records full-resolution
pixels and a subset of MERFISH deposits records centimetres, and 4,843 samples required
unit conversion. A section recorded in centimetres returns no spatial result in place of
an error, so unit correctness was verified against the quantisation of nearest-neighbour
spacing, which distinguishes a wrong unit from a wrong coordinate column where section
extent does not. Separately, the same material is deposited under multiple accessions, and
12% of an early headline count resolved to duplicates identified by hashing expression
matrices.

No single archive holds the atlas. GEO contributes 5,091 of the 7,620 samples and Zenodo a
further 989, and the measured units do not follow the sample counts, because the deposits
placed on general-purpose hosts are predominantly Visium HD and MERFISH
(Supplementary Figure 8a). Colon,
lung, breast and brain contribute the most measured units, and the fraction measured at
single-cell resolution, as opposed to spots or bins, varies between them (Figure 1c).
Xenium contributes the most measured units of any platform, followed by Visium HD and
MERFISH (Supplementary Figure 8b). The platforms separate into targeted panels, with
medians of 315 to
983 genes per sample, and whole-transcriptome assays, with medians of 18,085 to 42,266
(Supplementary Figure 8c). The separation holds for platform medians and is not complete:
285 of 1,576 samples from the imaging platforms measure at least 2,000 genes, 251 of them
on the 5,000-gene Xenium panel, and 74 of 6,044 samples from the sequencing platforms hold
fewer. Imaging-based platforms overtook sequencing-based platforms during 2025
(Supplementary Figure 8d). That shift is visible in the
samples themselves: median counts and median genes per measured unit both fall year on
year as the mix moves from spots to bins and cells (Extended Data Figure 1a, b). Cancer is
the largest
annotated disease category, ahead of healthy donors, and 19% of samples carry no disease
annotation (Extended Data Figure 1c).

### SpatialDM z-scores track physical interaction range, from collagen and integrin adhesion to interferon diffusion

We assembled a pair universe of annotated interactions spanning four physically distinct
classes (Figure 2a) and scored every pair in every section against decoys matched on
observed prevalence. Prevalence matching is necessary, since an abundance-confounded
control reproduces a clean and incorrect association. Two further annotated classes,
ligand-ligand and gap junction, enter the pooled comparison and are too small to be scored
on their own.

Pooled across classes, the mean normalised z separates annotated pairs from decoys at an
AUROC of 0.615, the median of 200 bootstrap resamples of pairs, against 0.500 when the
predictions are shuffled (Figure 2b). The separation holds in every class and in every
tissue examined (Figure 2c, d), with brain highest at 0.60 and skin lowest at 0.54.

How many sections the benchmark needs before it stops improving is a property of the
platform and not of the statistic. Visium reaches 95% of its gain above chance at 2,579
sections, Xenium at 246 and Visium HD at 129, while Stereo-seq does not reach it within
the 99 available, so a section is worth a different amount depending on the platform that
produced it (Extended Data Figure 2). Which component of the statistic carries the
separation also depends on the class: adhesion pairs are separated best by the maximum z
in their single best tissue, at 0.681 against 0.670 for the mean across tissues, while the
remaining classes are separated best by the mean, by margins of 0.004 or less, and for two
of the five classes the two scoring methods disagree about which component wins (Extended
Data Figure 3). A single summary of the statistic therefore hides the class structure.

Stratifying by signalling family shows that the statistic orders families by physical
interaction range (Extended Data Figure 4). Collagen and integrin adhesion reaches a median
maximum z of 6.37 over 217 annotated pairs, and interferon signalling 0.67 over 40. Each of
the four contact-dependent families ranks above each of the five diffusible families
(one-sided Mann-Whitney P = 0.008 over families). Within the ligand-receptor class, the
maximum z separates pairs whose ligand acts by contact from decoys better than pairs whose
ligand diffuses, by 0.054 AUROC (95% CI 0.019 to 0.083; Extended Data Figure 5e). The
statistic therefore detects contact-dependent interactions specifically, and not
interactions in general.

The consequence for canonical ligand-receptor inference is quantitative. Over 6,188
sections, spatial information improves on protein abundance alone by 0.0075 AUROC for
CellPhoneDB ligand-receptor pairs (95% CI -0.010 to 0.026), an interval that includes zero.
The gain is carried by the other classes: 0.145 for adhesion pairs (0.101 to 0.181), 0.053
for metabolite-receptor pairs (0.022 to 0.086) and 0.152 for receptor-receptor pairs, whose
35 pairs leave an interval that includes zero (-0.008 to 0.329; Extended Data Figure 5e). A second
method applied to the same sections and the same pairs agrees with the first at a per-pair
Pearson correlation of 0.997 and contributes nothing in combination (Extended Data
Figure 6).

A further confound bounds any proximity result. Nearest-neighbour distance between two
gene-positive populations tracks how often the two genes are detected in the same cell, at
approximately 1.5 times the median effect of the fifteen signalling families that appear
closest (Extended Data Figure 7). For the adhesion class, same-cell co-expression is a mediator and not a
confound, so adhesion cannot be assessed by this approach.

### Cross-tissue recurrence identifies no partner for any of 78 orphan receptors

Recurrence is the statistic most directly applicable to deorphanisation at corpus scale: a
true partner should co-occur with its receptor in more tissues than chance allows. We
applied this test to 78 orphan receptors, 75 of them G-protein coupled receptors and three
the ROR nuclear receptors, against 1,213 candidate partners. It returns no
significant pair at a false discovery rate of 5%, with a minimum q value of 0.082.

Two defects had to be excluded before that result could be interpreted. The empirical
p-value floor is one divided by the number of decoys plus one, here 5.8 x 10^-4, against a
Benjamini-Hochberg threshold of 5.3 x 10^-7 (Extended Data Figure 8a). The floor exceeds
the threshold by a factor of 1,095, so a single significant pair would have required
approximately 1.9 million decoys against the 12,473 available, and the absence of hits was
arithmetic. Replacing the empirical null with a parametric one exposed a second defect: a
negative binomial null is anti-conservative by a factor of 36 at P < 10^-4, and a
within-receptor null by 33.5, because 45% of the residual variance lies between partner
genes and not between receptors. PPIA alone is a top-1% outlier for 38 of 78 receptors
(Extended Data Figure 8c). A two-way null fitting receptor and partner margins separately
reduces the anti-conservatism to 3.7-fold (Extended Data Figure 8b). The corrected screen
remains empty, and because the null that produced it is still biased towards hits, the
negative result is conservative.

The statistic itself accounts for the outcome. Recurrence separates annotated
ligand-receptor pairs from decoys at AUROC 0.524 (95% CI 0.512 to 0.537), reaching 0.636
for adhesion pairs and 0.677 for receptor-receptor pairs, neither of which transfers to
orphan G-protein coupled receptors (Extended Data Figure 8d). On the same benchmark, the
spatial mean z reaches 0.619 and detection-based abundance alone 0.544, so recurrence
conditioned on observability is the weakest statistic available (Extended Data Figure 9).
Widening the gene universe would multiply tests of a near-uninformative statistic, and we
did not do so.

### AlphaFold3 with omicMSA separates interactions from decoys at AUROC 0.840

Co-folding separates interacting protein pairs from decoys at AUROC 0.840 on the benchmark
below, where recurrence reaches 0.524 on annotated ligand-receptor pairs. The two
benchmarks are different sets of pairs, so the comparison is indicative only. We
benchmarked folding engines directly, because the published
comparison supplies AlphaFold3 with its own alignment and RoseTTAFold2-PPI with
seven-fold deeper omic alignments, and attributes the resulting difference to the
alignment.

We completed the missing condition of that design. Arms B and D apply
AlphaFold3 and RoseTTAFold2-PPI respectively to the same omicMSA alignments; arm A applies
AlphaFold3 to alignments built here by a fast search. The fourth cell was not run, because
RoseTTAFold2-PPI accepts paired alignments only. All three run arms cover the same 2,500
pairs, 500 positive and 2,000 negative, and pass through identical scoring code.

The alignment contributes nothing. The paired difference between arm B and arm A in AUCPR
at one positive per 1,000 decoys is -0.060, with a bootstrap mean of -0.040 and a 95%
interval of -0.30 to +0.22. Arm A's alignments are the deeper of the two as
supplied to the model, with a median of 5,355 unpaired sequences per chain against 598,
because an omicMSA alignment is paired and holds only organisms in which both partners are
found. By AUROC the two AlphaFold3 arms are
indistinguishable, at 0.840 and 0.839, and both exceed RoseTTAFold2-PPI at 0.761, a
difference of +0.079 (95% CI +0.048 to +0.110) that favours AlphaFold3 in every one of
2,000 bootstrap resamples.

The ranking of the engines nevertheless depends on the prevalence assumed (Figure 3a).
AlphaFold3 leads at the native ratio of four decoys per positive and falls below
RoseTTAFold2-PPI beyond 104 decoys per positive on omicMSA alignments, and 183 on the fast
alignments. This reproduces, with the alignment held fixed, the reversal reported between
the main and supplementary figures of the original benchmark, and establishes that
supplying AlphaFold3 with the omicMSA alignment does not recover its performance in the
sparse regime. The deficit is a property of the engine.

AUCPR at this prevalence is itself fragile. Arm B's value is determined by a single pair:
excluding it moves arm B from 0.090 to 0.323 and leaves RoseTTAFold2-PPI at 0.290. That
pair is a T-cell receptor alpha V-domain modelled against histone H1t, a correctly
labelled negative that arm B ranks second of 2,500 with a 3,181 square angstrom interface
and that arm A ranks 1,558th. Top-k precision, which assumes no prevalence,
differs between the two AlphaFold3 arms by a single pair at 10 and at 25 ranked pairs and
is identical at 50 and 100.

Because these results rest on pairs selected and labelled by one group, we validated the
labels against an independent source. PrePPI predates RoseTTAFold2-PPI, originates from a
different group and applies a different method; it models 18,546 proteins, so for a pair
whose two proteins it models, absence from its published set is a scored rejection and not
missing data. On the 1,987 qualifying pairs, PrePPI agrees with the benchmark labels on
99.40%, disagreeing on 12, and substituting its calls changes every arm's AUROC
by less than 0.004. The same 12 label changes reduce AUCPR at one positive per
1,000 decoys by 41 to 51% across the three arms, which is a further argument for reporting
top-k precision.

The two models of that pair show where arm B's interface comes from. Folded on the omicMSA
alignment, a histone H1t strand is placed inside the TRAV12-3 beta-sandwich and buries
3,181 square angstroms at an interface pTM of 0.73; folded on the fast alignment, the same
two chains bury 1,084 square angstroms at an interface pTM of 0.16. A
correctly labelled negative therefore acquires a large modelled interface from the
alignment alone, which is why one pair can set AUCPR at this prevalence.

The benchmark carries one defect that cannot be corrected within it. Its positives are
drawn from proteins 9.6-fold better studied than its negatives, measured in an independent
literature graph, and re-weighting the negatives to match leaves an effective sample size
of 57 of 2,000 (Extended Data Figure 10). We therefore replaced it. The benchmark we take forward is the leakage-controlled human
gold standard of Bernett et al., whose positives are curated from HIPPIE and whose
negatives are sampled with node degree preserved. On the same independent reference it is
balanced to 1.09-fold, against 9.57-fold for the published set, and it shares 120 of its
274,500 pairs with it. A 500-pair pilot, 250 positive and 250 negative matched on the
positives' joint degree-and-size profile and folded by the same code, is in progress.

That the engine discriminates on receptor complexes at all is established separately, on a
panel where the answer is known: 16 chemokine receptors against each of 16 chemokines, 256
folds, labelled per cell from the Guide to Pharmacology. Interface pTM reaches an AUROC of
0.843 (95% CI 0.753 to 0.920) against a detection floor of 0.606, and interface PAE 0.827.
Because the panel is a complete matrix, all 32 proteins appear in both the binding and the
non-binding class, so study bias, alignment depth, length and disorder are identical
between the two by construction rather than by matching.

Running RoseTTAFold2-PPI over the same 256 cells puts the engine comparison on receptor
complexes for the first time; every previous measurement of it, this paper's included, is
on soluble protein pairs. It reaches an AUROC of 0.773 (95% CI 0.671 to 0.872), also well
clear of the floor, so the panel's labels carry signal that is not specific to one engine.
The paired difference, which is the quantity with the small variance because both engines
see the same cells, is +0.053 in AlphaFold3's favour with a 95% interval of -0.045 to
+0.165, and AlphaFold3 leads in 83.9% of 4,000 paired resamples. That is the same
direction and a comparable magnitude to the +0.079 measured on the 2,500-pair benchmark,
but 33 binders cannot resolve it: the honest statement is that the engine gap is
consistent with the benchmark on receptor complexes and not that it is confirmed there.
Resolving it would need roughly four times the binders, which is reachable by extending
the panel to the peptide-receptor pairs the same database curates.

### A co-folding screen of 5,000 candidate partners for 75 orphan receptors

Each folded pair is passed to an agent that assembles orthogonal evidence from expression
atlases, the literature and interaction databases, and then to a deterministic gate that
converts that evidence into a ranked verdict (Figure 3b). The gate is deterministic by
design, since an agent that both assembles and judges evidence will rationalise the
hypothesis it was given. Four of the layer's eight stages delegate a decision to an
agent and four are fixed code, and the cycle is re-entered whenever new evidence
arrives.

The gate's value depends on its rules firing, and three faults in it were found by
auditing the shortlist it returned. Two were wiring: the rule on partner breadth read a
column that existed only on the candidate sheet, and the rule on membrane topology
searched a fold directory the bulk screen never wrote to, so both returned no
contradiction for any candidate. The third was a gap in the topology rule itself, and it
was found by extracting the structures behind the verdicts. The rule flagged an interface
spanning both the cytoplasmic and the extracellular face, which no intact membrane allows,
but said nothing about an interface lying wholly on the cytoplasmic face. Nine of the
twelve pairs the repaired gate then confirmed were of that form, with a partner that never
enters the cytosol (ghrelin, SLIT2, complement C3, CCL28, IL-36Ra, interleukin-2) docked
against residues annotated as intracellular.

The rule as added asks whether the partner has a cytosolic surface at all, which is the
question the geometry poses. A partner that is itself a membrane protein has one, and two
proteins in the same bilayer may legitimately interface through their cytosolic faces; a
soluble partner has one only if it is annotated as cytosolic. Phrasing it as "is the
partner secreted" instead, which we tried first, let cathepsin G through: it carries no
secreted tag in the protein atlas although it is a granule protease. 53 of the 63
candidates carry a violation under the rule, every one of them on protein-atlas evidence
present for that gene and none on an absent annotation.

A fourth fault was in the evidence the gate reads rather than in the gate. The screen's
cached UniProt topology held no annotation for 18 of the 75 receptors, so anything reading
it concluded that a class A receptor has no transmembrane segments. The cache had been
written by a step that refused to save only when *every* receptor came back empty, and
never retried on a later run, so a partial fetch failure was permanent and silent. On a
re-fetch all 18 return the expected 15 topological features and seven helices, which makes
them failed calls and not annotation gaps.

A fifth fault was in a rule of our own, and it was the largest. The topology rule rejected
any fold whose interface lay on the receptor's cytoplasmic face. Tested on the 256-fold
panel, where 33 pairs are known binders and the correct pose is extracellular, it rejects
61% of the known binders and 55% of the known non-binders, so a pair that passes it is
less likely to be real (11.5%) than the base rate (12.9%). No variant of it separates:
flagging only interfaces that span both faces gives 10.8%, only cytoplasmic-only
interfaces 13.4%. AlphaFold3 models no lipid bilayer, so where it places a partner records
its docking success, about 40% either way, and not whether the pair binds. 47 of 51
rejections in the first pass cited this rule. It is now reported as a measure of pose
quality and takes no part in setting a verdict.

With that removed and both arms triaged, 63 candidates carry a verdict: 57 protein and the
6 metabolite pairs the calibrated gate admits. 18 are confirmed novel, all on the protein
arm (Figure 3g), against 4 when the topology rule was setting verdicts. The rest are 17
insufficiently supported, 15 attributable to a post-translational modification, 5
implausible, 4 subcomplexes and 4 promiscuous pockets. 53 of the 63 still carry a topology
violation, which is now recorded rather than acted on.

These are hypotheses that a non-discriminating filter was suppressing, and not findings:
the agent assigns low confidence to 17 of the 18, and the pipeline's own review layer
raises a compartment objection against 4 of them.

One pair is supported by more than that. If a secreted partner is modelled against the
cytoplasmic face, the fold is wrong rather than the hypothesis, and the construct can be
corrected: remove the membrane region and give AlphaFold3 only the receptor's
extracellular domain, so the wrong face does not exist. That is only possible where a
domain remains. Of the fourteen receptors here with a secreted partner, two have one,
GPR158 with 394 extracellular residues and GPR37 with 239; the other twelve have 21 to 54
residues of disconnected loop, which is not a foldable construct.

Folding the GPR158 extracellular domain against neuromedin S gives an interface PAE of
1.40 to 1.59 angstroms across 25 models, better than the 2.26 of the intact receptor. The
control is what makes that readable: truncation exposes the surfaces the rest of the
protein was covering, so the same domain was folded against albumin and lysozyme, which
have no reason to bind it. Those reach 22.8 to 24.9 and 12.7 to 14.3 angstroms, and every
one of the 25 candidate models is better than every one of the 50 decoy models. The cut
face is therefore revealing a surface rather than creating one. The same construct for
GPR142 and PACAP separates less cleanly, 3.32 against a best decoy of 5.74, and we do not
read it as support.

A second construct correction cuts the other way, and it is the more consequential of the
two. Every secreted partner entered the screen as its full preprohormone, signal peptide
included: 23 residues of 97 for CCL11, 24 of 116 for somatostatin, 26 of 116 for spexin.
That peptide is removed in the endoplasmic reticulum and is not present when the ligand
meets the receptor. Re-folding each pair with the mature chain, at the same single seed as
the screen so that only the construct differs, moves the interface PAE by a median of
+4.60 angstroms over the first 11 pairs measured: better for one, unchanged for two, and
worse for seven, with CCL11 at GPR132 going from 3.01 to 23.12 and interface pTM from 0.56
to 0.13.

The collapse is not a broken construct. The mature sequences match the UniProt chain
boundaries, every alignment row retains the query-position count of its query, and both
chains fold as well as before: the receptor's mean pLDDT moves by a median of -0.4 and the
partner's by -0.2. Only the interface goes. For most of these pairs the signal peptide was
not merely misplacing the partner, it was supplying the modelled interface, and the
confidence the screen recorded for them belongs to a peptide that does not exist in vivo.
One of the pairs affected, CCL11 at GPR132, is among the eighteen. The remaining 35
re-folds are in progress and the shortlist will be re-ranked on them. No metabolite candidate is confirmed:
the agent calls the GPR26 pairs promiscuous pockets and both noradrenaline pairs the same,
which is the conclusion the counter-screen reached from the folds alone.

The screen covers 5,000 candidate pairs across 75 orphan receptors, ranked by the residual
of the two-way null so that an abundant partner does not dominate (Figure 3c). 4,913 of the
5,000 folded, and the screen was closed there. All 146 metabolite candidates folded, against
4,767 of 4,854 protein candidates. The 87 not folded are not a random sample: 85 of them are
the entire subset whose partner had no omicMSA, so the single-sequence comparison the design
allowed for has no data, and the remaining two exhausted GPU memory. They are larger than
average because the partners that lack an omicMSA are large proteins, and not because large
complexes failed: of the 4,471 candidates at or above the smallest unfolded size, 4,384
folded.

The two candidate kinds cannot be scored on a common axis. A metabolite candidate is folded
as the small molecule in the receptor pocket, and a protein candidate as a protein-protein
interface. Median interface pTM is 0.84 for the former and 0.24 for the latter, and median
buried surface area 406 against 3,011 square angstroms. Ranking the two
together would place every metabolite above every protein for reasons of physics.

Within the metabolite candidates, a 0.5 gate on interface confidence carries no
specificity. Of the 22 metabolite partners folded against at least three receptors, 12
reach an interface pTM of 0.5 against every receptor tested; no protein partner of 690
does. The score is saturated against that gate, clearing 0.5 for 97% of metabolite folds
and 0.8 for 80%. We first read this as the score carrying no information on this arm. That
does not follow, and a counter-screen shows it is wrong.

We folded each of 16 ligands against each of 16 receptors whose cognate ligand is known,
256 folds, with labels from ChEMBL; the 21% of off-diagonal cells that have measured
activity are held out as ambiguous so they are not counted as negatives. Interface pTM
places the cognate ligand first in its own receptor's panel for 10 of 16 receptors, with a
median rank of 1 against a chance median of 8.5, and separates cognate from clean negative
at an AUROC of 0.951 (95% CI 0.902 to 0.985) against a detection floor of 0.711 at this
sample size (Figure 3e). The receptor chain's own pLDDT ranks at chance, median rank 8,
which is the control that the measurement is of the ligand. Saturation against a threshold
is therefore not an inability to rank, and the two claims have to be separated before a
gate is set.

Placed on that scale, the orphan metabolite folds sit where the known non-binders sit:
median interface pTM 0.84 against 0.83 for clean negatives and 0.93 for cognate pairs, and
median ligand pLDDT 64.5 against 65.6 and 82.1 (Figure 3d). The screen is measuring these
candidates, and what it says about most of them is that they are not cognate pairs.

The operating point comes from the same 16 receptors, fitted before any orphan fold was
inspected: interface pTM at least 0.91 and ligand pLDDT at least 77.0, each the value that
holds precision at 50% on the known panel, at 75% and 88% cognate recall. Buried area and
contact count reach 50% precision at no threshold on this arm and are not used. Ten of 146
orphan metabolite folds pass, six distinct receptor-molecule pairs: GPR26 with glutamate,
GABA and acetylcholine, GPR85 and GPR153 with noradrenaline, and GPR150 with GABA. The two
calibrated terms select the same folds here, so the gate is one cliff and not a cascade.
GPR26 taking three unrelated molecules at a cut admitting 6.3% of known negatives is a
permissive pocket, not three ligands.

Two receptors reaching the bar on one molecule is the pattern worth testing, so we tested
it. Noradrenaline was folded against 15 receptors that do not bind it, one that does and
the two candidates (Figure 3f). Four of the 15 negative controls clear the calibrated bar,
27% against the 6.3% the benchmark panel gives at the same cut. GPR153 ranks sixth of 18
and clears the bar; GPR85 ranks seventh and fails it. Both rank below ADORA2A, a purinergic
receptor that does not bind noradrenaline. In the reciprocal arm neither candidate is
confident against any of 16 other ligands, so the two are selective receptors presented
with a promiscuous molecule. The noradrenaline pairs are not supported.

One result of that counter-screen applies to the whole metabolite arm. GPR85 with
noradrenaline scored interface pTM 0.93 and ligand pLDDT 79.9 in the screen, which supplies
the ligand as a chemical component code, and 0.90 and 73.5 in the counter-screen, which
supplies the same molecule as SMILES. The gap straddles the threshold, so the input
representation can move a candidate across the decision boundary and no single fold of a
small molecule should be read as a measurement.

The protein arm needed its own correction, and it came from the benchmark rather than from
a new experiment. The arm had been gated on the thresholds the RoseTTAFold2-PPI paper
published: interface pTM at least 0.5, buried area at least 800 square angstroms, interface
pLDDT at least 70, no clash. That gate selects on quantities this benchmark does not
support. The AUROC of 0.840 reported above is computed on interface PAE; interface pTM and
interface pLDDT reach 0.821 and 0.752 on the same pairs, and interface pLDDT is the term
that does the selecting, taking the arm from 151 folds to 25.

It is also the term least able to survive a change of setting. Measured among the
benchmark's negatives, where nothing is true and any trend is artefact, median interface
pLDDT rises from 57.3 to 65.7 across quartiles of alignment depth (86 to 1,827 paired
sequences; Spearman rho = 0.312), against a cut at 70. Interface PAE moves with depth at
rho = -0.086. On the orphan arm the same split appears against complex size: interface pTM
and buried area rise with it (rho = 0.362 and 0.420) and interface PAE does not
(rho = -0.071).

We therefore refitted the protein gate on interface PAE, anchored to the published gate's
own false-positive rate on the benchmark so that any gain is recall and not a looser bar.
At 2.40% of known decoys the cut is 3.75 angstroms (95% bootstrap interval 3.17 to 4.26),
and recall rises from 37.2% to 50.2% with precision from 79.5% to 83.9%. Buried area is
dropped because it is redundant once interface PAE gates: adding it back changes none of
the 2,500 benchmark pairs and none of the orphan candidates, so it contributed only its
dependence on size.

Transferred to the screen, the refitted gate selects 57 of 4,767 protein folds against 25,
sharing only 13, across 37 receptors and 52 partners against 19 and 23. The 25 selected by
the published gate were smaller than the folds around them (median 641 against 831 tokens,
Mann-Whitney P = 1.5 x 10^-3); the 57 are not (843 against 830, P = 0.40). Their interface
PAE runs 2.02 to 3.72 angstroms. These are the candidates on which the evidence gate
acts.

One property of interface pTM is why the protein arm is not gated on it. Across the
protein arm it rises with the size of the complex folded (Spearman rho = 0.362 over 4,767
folds), and the fraction clearing 0.5 climbs from 0.2 to 1.3% in the eight smallest size
deciles to 3.1% in the largest, so ranking on it ranks partly on size. Standardising
within size deciles removes the dependence (rho = 0.004) and retains only 18 of the top 60
candidates selected without it. Interface PAE, which the arm is gated on instead, does not
carry this dependence (rho = -0.071), and the 57 candidates it selects are no larger than
the folds around them (median 843 against 830 tokens, P = 0.40) where the 25 the published
gate selected were smaller (641 against 831, P = 1.5 x 10^-3).

Two limits remain on the protein arm. Its operating point is fitted on a benchmark of
soluble protein pairs; the counter-screen shows that it transfers, the cut refitting to
3.24 angstroms on receptor complexes against 3.75 fitted on soluble pairs, inside the
latter's bootstrap interval of 3.22 to 4.27. And interface confidence has still not been
measured against any orphan receptor whose answer is known, so the candidates are the
pairs the evidence survives rather than the pairs an experiment has supported.

## Discussion

A proximity statistic computed on spatial transcriptomics detects interactions in
proportion to the physical range over which they act, and for canonical ligand-receptor
pairs it adds 0.0075 AUROC, an amount indistinguishable from zero, to what protein abundance
already provides. This does not reduce
the value of the atlas; it relocates it. Contact-dependent biology, including adhesion,
juxtacrine signalling and direct receptor engagement, is where the data discriminates, and
is where spatial methods are best applied.

For deorphanisation the implication is that cross-tissue recurrence is the wrong
instrument. At AUROC 0.524 for annotated ligand-receptor pairs, no increase in corpus size
recovers it, and the null required to test it is anti-conservative by a factor that would
need to be modelled before any hit could be believed. Structure supplies what proximity
does not, and the benchmark reported here establishes the conditions: AlphaFold3 on any
adequate alignment, with top-k precision as the operating metric, and with the
understanding that its advantage over RoseTTAFold2-PPI does not survive the sparse regime
of a proteome-wide screen.

The screen itself demonstrates a limit of co-folding that applies beyond this application.
Interface confidence for a small molecule in a G-protein coupled receptor pocket is
near-saturated and effectively independent of the receptor, so it cannot be used to rank
metabolite candidates without a counter-screen. We report this because the same measure is
widely used to triage ligand hypotheses.

Three limitations bound these conclusions. The folding benchmark's labels are corroborated,
but its pairs remain study-biased: its positives come from proteins 9.6-fold better studied
than its negatives, and until the curated replacement is folded every protein-side number
here rests on that set. The replacement is balanced to 1.09-fold on the same reference, so
it tests the engine comparison rather than assuming it. Finally, the deorphanisation screen covers 4,913 of
its 5,000 pairs; the 87 it does not cover are not a random sample, since 85 of them are the
entire subset whose partner had no alignment.

## Methods

### Atlas assembly

Candidate datasets were harvested across fourteen search lanes, and each was assigned one
of six verdicts by a curation agent: ready, archive bundle only, restricted access, not
human, not spatial, or no processed data. A dataset reached through more than one archive
was counted once, under its most favourable verdict. Expression matrices and coordinates of
the datasets judged ready were retrieved and materialised into a single `.h5ad` schema from
seven source formats. Each sample was assigned exactly one fate, so that the counts in
Figure 1b sum to the 11,667 samples of the processed datasets. Coordinate units were normalised by
gating on the quantisation of nearest-neighbour spacing: the fraction of nearest-neighbour
distances at the modal value distinguishes a wrong unit, which rescales, from a wrong
coordinate column, which does not, where section extent does not separate the two cases.
Duplicate deposits were identified by hashing expression matrices, since the same material
appears under multiple accessions and version-specific identifiers. Cell type annotation
used organ-specific CellTypist models. Every materialised file was checked against the
schema by a review agent.

### Interaction scoring and the pair universe

Annotated interactions were taken from CellPhoneDB and grouped into six classes by its
directionality annotation, with pairs whose ligand is a metabolite-producing enzyme forming
a class of their own. The four classes with at least 200 scored pairs, decoys included, are
analysed on their own, and ligand-ligand and gap-junction pairs enter pooled comparisons
only. Each pair was scored
per section with SpatialDM. Decoys were matched on observed prevalence. The z of a pair was
standardised within each section against the decoys of that section, averaged within each
tissue, and summarised per pair as the mean and the maximum across tissues, so that a
heavily sampled tissue cannot dominate. AUROC was computed over pairs, and its spread was
estimated from 200 bootstrap resamples of pairs; the null distribution is the same
resamples with the predictions shuffled. Saturation points use the threshold 0.5 + 0.95 x (plateau - 0.5); taking
95% of the AUROC treats zero as the floor and inflates the apparent saturation point
approximately tenfold.

### Orphan recurrence null

Counts were modelled with a two-way additive null in which receptor and partner margins
enter separately with a natural cubic spline in the observability covariates (log samples,
log abundance, log detection), fitted by Poisson offset cycling over the receptor by
partner grid. Covariates downstream of calling were excluded. Goodness of fit was assessed
by the randomised probability integral transform on held-out rows and by the ratio of
observed to expected tests at every threshold reported. P values were corrected by the
Benjamini-Hochberg procedure. The empirical p-value floor was compared with the
Benjamini-Hochberg threshold before the screen was run.

### Folding arms

Arm B folds with AlphaFold3 on the published omicMSA alignments, supplied through the
per-chain `pairedMsa` and `unpairedMsa` fields with the data pipeline bypassed. Arm A folds
with AlphaFold3 on alignments constructed here by GPU-accelerated MMseqs2. Template search
is disabled in both, so that the difference between them isolates the alignment. Arm D runs
RoseTTAFold2-PPI on the same omicMSA alignments. All arms ran on one host, recorded per
fold, because identical weights and seeds move interface pTM by several times the signal
between machines. Scoring passes through one parameterised script for every arm. Interface
terms include a minimum-separation clash check, since un-relaxed trajectories report large
contact counts at separations no interface adopts.

### Benchmarks

The folding benchmark is a 2,500-pair subsample, 500 positive and 2,000 negative, of the
deposited RoseTTAFold2-PPI benchmark, sized from the bootstrap variance of that set. AUCPR
is computed with decoys re-weighted to the stated prevalence. Independent label validation
used PrePPI restricted to pairs for which both proteins are modelled. The replacement
benchmark is the gold standard of Bernett et al. (figshare 10.6084/m9.figshare.21591618,
version 4), whose positives come from HIPPIE v2.3 and whose splits were built with KaHIP
over a SIMAP2 all-against-all sequence-similarity matrix. Its pilot takes 250 positives at
random from the pairs for which both chains have an omicMSA and which appear in neither
other benchmark, and matches 250 negatives to those positives' joint distribution over
literature degree and complex size, rather than to each margin separately.

### Orphan screen

Candidates were ranked by the residual of the two-way null. The three ROR nuclear
receptors, which are not G-protein coupled receptors and whose nominations reflected
hepatocyte co-expression, were excluded, leaving 75 receptors. Each candidate was folded
with AlphaFold3 on omicMSA alignments. 85 of the 5,000 have no alignment for the partner.
These were intended to be folded from single sequence, but their inputs were written with
no alignment field at all, which AlphaFold3 rejects when it is run without its data
pipeline, so none of them produced a structure and all 85 are among the 87 candidates the
screen does not cover. A metabolite candidate is supplied as its small
molecule, and the partner named is the enzyme or transporter that produces it. Folds were scored by the same
per-fold code as the benchmark arms. Gates are arm-specific, because one set of
thresholds cannot serve both, and both are fitted rather than adopted. For a protein
candidate the gate is a minimum interface PAE of at most 3.75 angstroms with a minimum
inter-chain separation of at least 1.5 angstroms. For a metabolite candidate it is an
interface pTM of at least 0.91 and a pLDDT of at least 77.0 on the ligand chain itself,
with the same clash check.

The protein cut is fitted on the 2,500-pair benchmark, at the false-positive rate the
published gate (interface pTM 0.5, buried area 800 square angstroms, interface pLDDT 70,
no clash) achieves there, which is 2.40% of its 2,000 negatives. Anchoring on the decoy
rate rather than on a round threshold is what makes the two gates comparable: a cut chosen
any other way changes recall and stringency together. The cut is quoted with a bootstrap
interval over the negatives, since it is a quantile of 2,000 points and not an exact
quantity. Interface PAE replaces interface pTM and interface pLDDT because it is the metric
the benchmark AUROC is computed on, because it is the least dependent on alignment depth of
the four candidate metrics, and because it is the only one not correlated with complex size
on the orphan arm. Buried area is dropped after checking that it is redundant: the gate
returns the identical candidate set with and without it, on the benchmark and on the
screen.

The metabolite thresholds are fitted on receptors whose answer is known. They differ from
the published protein-protein gate for three measured reasons, each of which also rules
that gate out for this arm. A buried area of 800 square angstroms is a size threshold and
not a confidence one: a small molecule buries 200 to 700, so applying it removes 92% of the
arm by construction. Interface pLDDT averaged over both chains is dominated, for a ligand
fold, by the receptor's own pocket residues (median 85.0 against 64.6 for the ligand), so
it reports the receptor and not the candidate; the per-chain value is used instead. And a
0.5 cut on interface pTM passes 97% of this arm. Interface PAE, which gates the protein
arm, is not used here either: at most 5 angstroms it passes 92% of metabolite folds, so it
is saturated on this arm in the way interface pTM is.

The fitted cuts come from a 256-fold counter-screen: 16 ligands against each of 16
receptors with a known cognate ligand, spanning five ligand families, folded and
scored by the same code as the screen. Pairs were labelled from ChEMBL, and the 51
off-diagonal cells with any recorded activity were held out as ambiguous. For each
candidate score we took the threshold at which precision on that panel reaches 50%, and
report its 5th and 95th percentiles over 2,000 bootstrap resamples of the panel: interface
pTM 0.91 (0.91 to 0.93) and ligand pLDDT 77.0 (76.8 to 80.4). Buried area and contact
count do not reach 50% precision at any threshold on this arm, so no cut exists for them
and neither is used. Discrimination was measured as the rank of each receptor's cognate
ligand within its own 16-ligand panel and as AUROC against the 189 clean negatives, with
the detection floor for 16 positives and 189 negatives reported beside it.

The protein counter-screen is 275 further folds, built by the same pairing and masking
code as the screen and folded by the same command, so its operating point is measured on
the path the screen uses. It is in two blocks. The first is 16 chemokine receptors against
each of 16 chemokines: that geometry is the screen's own, a secreted protein meeting the
receptor's extracellular face, and the interaction map is curated. Pairs are labelled per
cell from the Guide to Pharmacology (2026.3.1 release), giving 33 binders and 223
negatives; a pair counts as a binder if any interaction is recorded for it, antagonists
included, because the question is whether the complex forms. Absence is informative here
in a way it would not be for an arbitrary protein pair, since chemokine cross-reactivity
is mapped in detail. The second block is 19 folds of one seven-helix bundle against
another: six heterodimers with structural or pharmacological support, twelve receptor
pairs with no dimerisation evidence, and GPR62 with ADORA1 held out as its own class. That
block is underpowered as a test by construction, since at six positives and twelve
negatives the AUROC detection floor is 0.79 and the best one-sided rank p available for a
single held-out pair is 0.077; it is read as a positive control instead, on whether the
pipeline reproduces an obligate heterodimer it is known to get right.

RoseTTAFold2-PPI was run over the same 256 cells. Its paired alignments are not those
AlphaFold3 received: the model takes one concatenated alignment with low-quality query
positions deleted rather than gapped, redundancy-filtered at 90% identity, which is the
format its authors ship. We rebuilt that format rather than approximating it, and checked
the rebuild before using it, on pairs the authors did supply: the paired query is
identical for 24 of 24 and the depth distribution matches at 1.00-fold, and re-scoring
those pairs reproduces the stored probabilities at Spearman 0.977 with a median absolute
difference of 0.004. The comparison is paired throughout, since both engines see the same
cells and the difference is the quantity with the small variance.

An important limitation of this panel is that its alignments are shallower than the
screen's: a median of 242 paired sequences per complex against 3,506, because chemokines
are short and the paired alignment holds only organisms in which both chains are found.
That matters for a threshold on interface pLDDT, which moves with depth, and much less for
one on interface PAE, which does not.

Candidates whose partner is secreted were re-folded with the receptor truncated to the
topological domains UniProt annotates as extracellular, with query positions removed from
the alignment by position rather than by character so the frame is preserved. A truncated
receptor is folded against albumin, lysozyme and ribonuclease 1 as well as its candidate,
because cutting a protein exposes the faces its own structure was covering and a decoy
that docks as well as the candidate means the construct made the surface. Five seeds with
five samples each, so 25 models per pair.

The follow-up counter-screen on noradrenaline is two arms of a further 50 folds: the
molecule against 18 receptors (15 that do not bind it, ADRB2 as a positive control and the
two candidates), and each candidate against the 16 panel ligands. It was folded by the
same code, with the ligand supplied as SMILES. The screen itself supplies metabolites as
chemical component dictionary codes, and the two representations do not give the same
score for the same pair.

### Code and data availability

Each figure is produced by one notebook in `manuscript/`, which reads from the tables in
`lr_atlas/bench/` and `structural_modelling/results/`. Figure conventions are shared
through `manuscript/figstyle.py`. Figure legends are held as the final markdown cell of the
notebook that draws each figure.

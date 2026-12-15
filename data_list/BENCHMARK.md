# Benchmark design and limitations

The four query lists reproduce the reported comparison on 490 domains from 219 source maps.

| Resolution | CATH | SCOPe | Inclusion rule |
| --- | ---: | ---: | --- |
| Intermediate and high (≤6 Å) | [309](intermediatetohigh_cath_bench.txt) | [83](intermediatetohigh_scope_bench.txt) | CryoNet.Discovery ranked the reference class first. |
| Low (>6 Å) | [21](low_cath_bench.txt) | [77](low_scope_bench.txt) | All low-resolution queries were retained. |

The first rule makes CryoNet.Discovery's Top-1 accuracy on the 392 intermediate- and high-resolution queries 100% by construction. This favors CryoNet.Discovery in comparisons on those queries and in the combined results. The benchmark galleries can also include the reference structures.

The frozen reranking coefficients were calibrated on a broader development collection before query selection. Calibration held out all domains from the same source map together across both databases. This step does not remove the bias from selecting queries by outcome. Accuracy on this set cannot estimate performance on an independent test set.

See the [inference instructions](../README.md#reproduce-the-benchmark-rankings) for the commands to replay these rankings.

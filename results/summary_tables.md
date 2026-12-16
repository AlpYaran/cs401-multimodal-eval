# Benchmark Summary Tables

## 1. Overall Performance (All 8 Conditions, 80 Runs / Matcher)

| Matcher              |   Runs |   Med. Latency (ms) |   Mean Inliers | Mean Inlier Ratio   |   Med. Corner Err (px) |   Failed (inf) | SR@10px   | SR@25px   | SR@50px   |
|:---------------------|-------:|--------------------:|---------------:|:--------------------|-----------------------:|---------------:|:----------|:----------|:----------|
| SIFT                 |     80 |                61.6 |            6.9 | 30.9%               |                  437.3 |             11 | 0.0%      | 0.0%      | 0.0%      |
| LightGlue+SP         |     80 |                52.5 |           23.3 | 41.5%               |                   30.6 |             14 | 1.2%      | 42.5%     | 53.8%     |
| EfficientLoFTR       |     80 |                87   |           15.9 | 9.0%                |                  419.6 |              0 | 6.2%      | 17.5%     | 21.2%     |
| MatchAnything-ELoFTR |     80 |               223.7 |           23.9 | 17.8%               |                  266.9 |              9 | 2.5%      | 12.5%     | 25.0%     |

## 2. Unperturbed RGB-TIR Pairs (0 deg, 1.0x, blur=0; 10 Pairs)

| Matcher              |   Runs |   Med. Latency (ms) |   Mean Inliers | Mean Inlier Ratio   |   Med. Corner Err (px) |   Failed (inf) | SR@10px   | SR@25px   | SR@50px   |
|:---------------------|-------:|--------------------:|---------------:|:--------------------|-----------------------:|---------------:|:----------|:----------|:----------|
| SIFT                 |     10 |                63.7 |            7.8 | 28.6%               |                  433   |              2 | 0.0%      | 0.0%      | 0.0%      |
| LightGlue+SP         |     10 |                54.6 |           33.8 | 41.2%               |                   19.7 |              2 | 10.0%     | 60.0%     | 60.0%     |
| EfficientLoFTR       |     10 |                87.8 |           26.1 | 9.8%                |                   41.2 |              0 | 40.0%     | 50.0%     | 50.0%     |
| MatchAnything-ELoFTR |     10 |               224.9 |           41.9 | 20.8%               |                   30.6 |              0 | 10.0%     | 50.0%     | 70.0%     |

## 3. Day vs. Night Breakdown (Unperturbed, 5 Day / 5 Night)

| Matcher              |   Day Med. Err (px) |   Night Med. Err (px) |
|:---------------------|--------------------:|----------------------:|
| SIFT                 |               440.4 |                 425.6 |
| LightGlue+SP         |                15.3 |                  70.2 |
| EfficientLoFTR       |                 8   |                  97.1 |
| MatchAnything-ELoFTR |                38.9 |                  23.2 |

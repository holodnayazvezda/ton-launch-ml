"""Integrity references for the deployed model. Independent of loading order."""

BASELINE_BUNDLE = "8224ee83a1f948e5e79ae763501aebd5cc2fa765a19fc72236537ad0cad671ee"
POLICY_BUNDLE = "42586d3bac1970cf1d4af5c1fa10cd684115e674bfc9b0bf2b93688b28126341"
CASH = "7c17970794ff72f2a4ba61bbca4661f14ed19b55c2ab3ce62244b66dbb837974"
CASH_AUDIT = "04c1c32e089971ccc4fcc6157d407c3364bafcf6a65c28144d9447c104432a70"
EARLY_BUNDLE = "328bfda1d820c3cdbd30f44e1b0112353478ebcbc1ae94cce9c7760b7f5f7ead"
OUTCOME_WEIGHTS = "4a03f81e6adc9a91911fdf32da99f23f43c25b5f99ac35c62f9653cb99a0de93"

# Both stages use the same training cutoff. The later freeze time identifies
# historical examples that were already known before the release.
OPENING = "61545c265c3d04deb2f45e6e8f97eaf1d31a006fd2c8bcbe6dabc4428a9a07d0"
EXIT = "05370e8880075ddeb6aad43078dbbec9e69297a77f480d9e2fc2e1429320b978"
FROZEN_UTC = 1_798_830_410
EXAMPLE = "fed6fa6fdc87778c366c899692f2fad35c2603f8f4acd8e6561e8160c707d7ff"

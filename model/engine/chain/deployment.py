from model.engine.chain.validation import require

FACTORY = "0:2691DE0F77FC60516E1BF4C2EBCA07F448E7D1D845156BF882B555869D807684"
FACTORY_ACCOUNT = bytes.fromhex(FACTORY.split(":", 1)[1])
MEME_CODE_HASH = "f4ba4ebd2678dde0c750564bd22ee0876aa2f39a1e8d3aacb606ba0c39a71d9a"
MEME_LIBRARY_HASH = "4b33b12bd3acfccfebf1e5e104ccb13c48f3e55625b07e1a33ebb29abab7bdfc"
DEPLOY_MEME = 0x6FF416DC
DEPLOY_CUSTOMIZED_MEME = 0x632F5D1C
INIT_MEME = 0x796F5A0C
DEPLOY_REQUESTS = {
    DEPLOY_MEME: "DeployMeme",
    DEPLOY_CUSTOMIZED_MEME: "DeployCustomizedMeme",
}


def fixed_prefix_address(state_init_hash):
    require(len(state_init_hash) == 32, "expected a 256-bit StateInit hash")
    # v3.1 fixes exactly the first byte to the canonical Factory's shard prefix.
    return f"0:{(FACTORY_ACCOUNT[:1] + state_init_hash[1:]).hex().upper()}"


def affiliate_config(body):
    if not body.load_bit():
        return None
    return {"id": body.load_bytes(32).hex(), "fee_bps": body.load_uint(16)}

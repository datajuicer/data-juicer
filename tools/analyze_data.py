from loguru import logger

from data_juicer import recipe
from data_juicer.config import init_configs


@logger.catch(reraise=True)
def main():
    cfg = init_configs(allow_auto=True)
    recipe.analyze(cfg)


if __name__ == "__main__":
    main()

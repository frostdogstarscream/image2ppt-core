"""Run the native synthesis worker using environment configuration."""
from product.native_worker.config import Config
from product.native_worker.service import NativeWorker, create_app


def main():
    config = Config.from_env()
    worker = NativeWorker(config)
    if config.mode in ('push', 'both'):
        import uvicorn
        uvicorn.run(create_app(worker), host='0.0.0.0', port=config.port)
    else:
        worker.start()
        try:
            while not worker.stop.wait(1):
                pass
        except KeyboardInterrupt:
            worker.close()


if __name__ == '__main__':
    main()

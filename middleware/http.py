import time
import sys
import json

from pathlib import (
    Path
)

from starlette.responses import Response

sys.path.append(str(Path(__file__).parent.parent))

from starlette.middleware.base import (
    BaseHTTPMiddleware,
    RequestResponseEndpoint
)
from starlette.requests import (
    Request
)
from utils.logger import (
    Logger
)

LOGGER = Logger(__file__, log_file='http.log')

class LogMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        start_time = time.time()
        response = await call_next(request)
        processed_time = time.time() - start_time
        LOGGER.log.info(f"{ request . client . host } - { request . method } { request .url. path } { request . scope ['http_version']} { response . status_code } { processed_time :.2f}s")
        return response

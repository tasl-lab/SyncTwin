import json
import socket
import struct
import threading
import unittest

import numpy as np


from synctwin.online.backends.foundationpose import (
    FoundationPoseBackendClient,
    MAGIC,
    PREFIX,
)


def read_exact(connection, size):
    chunks = []
    while size:
        chunk = connection.recv(size)
        if not chunk:
            raise EOFError
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


class FoundationPoseBackendProtocolTests(unittest.TestCase):
    def test_shapes_operation_and_metre_to_millimetre_conversion(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        observed = {}

        def serve():
            connection, _ = listener.accept()
            with connection:
                magic, header_size, rgb_size, depth_size, mask_size = PREFIX.unpack(
                    read_exact(connection, PREFIX.size)
                )
                observed["magic"] = magic
                observed["metadata"] = json.loads(read_exact(connection, header_size))
                read_exact(connection, rgb_size + depth_size + mask_size)
                pose = np.eye(4)
                pose[:3, 3] = [0.1, -0.2, 0.75]
                response = json.dumps({
                    "ok": True,
                    "operation": "register",
                    "pose_camera_m": pose.tolist(),
                    "stage_ms": {"register_total_ms": 12.0},
                }).encode()
                connection.sendall(struct.pack("!I", len(response)) + response)
            listener.close()

        thread = threading.Thread(target=serve)
        thread.start()
        client = FoundationPoseBackendClient("127.0.0.1", port, timeout=2.0)
        client.connect()
        result = client.estimate(
            tracking_id=2,
            database_id=3,
            rgb=np.zeros((6, 8, 3), dtype=np.uint8),
            depth_raw=np.ones((6, 8), dtype=np.uint16),
            mask=np.ones((6, 8), dtype=np.uint8),
            intrinsics={"fx": 1, "fy": 2, "ppx": 3, "ppy": 4},
            depth_scale_m=0.001,
        )
        client.close()
        thread.join(timeout=2)

        self.assertEqual(observed["magic"], MAGIC)
        self.assertEqual(observed["metadata"]["height"], 6)
        self.assertEqual(observed["metadata"]["width"], 8)
        self.assertEqual(observed["metadata"]["operation"], "register")
        np.testing.assert_allclose(
            np.asarray(result["T_complete2partial"])[:3, 3],
            [100.0, -200.0, 750.0],
        )
        self.assertIn(2, client.registered_ids)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Loopback TCP <-> Unix-socket relay for one client at a time.

Normal use does not need this: forward the daemon socket with
    ssh -N -L 127.0.0.1:5601:/tmp/picar-overhead-yi/control.sock yi@PI
Use the relay only if that SSH client cannot forward to a Unix socket, and then
tunnel its TCP port instead (ssh -N -L 5601:127.0.0.1:5601 yi@PI).  It binds to
127.0.0.1 only, so the daemon is never exposed on the network.
"""
import argparse
import selectors
import socket


def serve(unix_path, port, once=False):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port))
    server.listen(1)
    while True:
        client, _ = server.accept()
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            upstream.connect(unix_path)
            selector = selectors.DefaultSelector()
            selector.register(client, selectors.EVENT_READ, upstream)
            selector.register(upstream, selectors.EVENT_READ, client)
            alive = True
            while alive:
                for key, _ in selector.select():
                    data = key.fileobj.recv(4096)
                    if not data:
                        alive = False
                        break
                    key.data.sendall(data)
        except OSError:
            pass
        finally:        # closing the Unix side makes the daemon stop and disarm
            upstream.close()
            client.close()
        if once:
            break
    server.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--socket", default="/tmp/picar-overhead-yi/control.sock")
    parser.add_argument("--port", type=int, default=5601)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    serve(args.socket, args.port, args.once)

#!/bin/bash

if [ "$ROLE" = "server" ]; then
  python -m fl_server.server
elif [ "$ROLE" = "client" ]; then
  python -m fl_client.client
else
  echo "ROLE not set (server/client)"
fi

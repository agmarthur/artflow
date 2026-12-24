#!/bin/sh
# Deixa `import artflow` funcionar em qualquer pasta para este usuário (sem sudo).
# Para desfazer: ./instalar.sh remover
set -e
cd "$(dirname "$0")"
SITE=$(python3 -m site --user-site)
if [ "$1" = remover ]; then rm -f "$SITE/artflow.pth"; echo "removido"; exit; fi
mkdir -p "$SITE"
pwd > "$SITE/artflow.pth"
cd / && python3 -c "import artflow as af; print('ArtFlow', af.__version__, 'instalado:', af.info())"

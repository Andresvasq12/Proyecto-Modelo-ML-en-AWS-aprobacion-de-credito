"""
Construye la imagen Docker del proyecto y la sube al repositorio ECR.

Ejecutar desde la raíz del proyecto (Docker Desktop debe estar corriendo):
    uv run --no-project python -m aws_sagemaker.construir_imagen
    uv run --no-project python -m aws_sagemaker.construir_imagen --sin-push   # solo build local
"""
import argparse
import base64
import subprocess

from . import config


def construir(uri_imagen: str) -> None:
    subprocess.run([
        'docker', 'build',
        '--platform', 'linux/amd64',
        # SageMaker no acepta índices OCI con attestations: imagen simple
        '--provenance=false', '--sbom=false',
        '-f', config.DOCKERFILE,
        '-t', uri_imagen,
        '.',
    ], check=True, cwd=config.ROOT_DIR)


def login_ecr(sesion) -> None:
    datos = sesion.client('ecr').get_authorization_token()['authorizationData'][0]
    usuario, clave = base64.b64decode(datos['authorizationToken']).decode().split(':', 1)
    subprocess.run(
        ['docker', 'login', '--username', usuario, '--password-stdin', datos['proxyEndpoint']],
        input=clave.encode(), check=True,
    )


def main(sin_push: bool = False) -> None:
    ctx = config.contexto()
    uri = ctx['uri_imagen']
    print(f'Construyendo {uri}...')
    construir(uri)
    if sin_push:
        return
    login_ecr(ctx['sesion'])
    subprocess.run(['docker', 'push', uri], check=True)
    print(f'Imagen disponible en {uri}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build + push de la imagen a ECR.')
    parser.add_argument('--sin-push', action='store_true', help='Solo construir la imagen local.')
    main(sin_push=parser.parse_args().sin_push)

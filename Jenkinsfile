pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    environment {
        IMAGE_NAME = 'house-price-api'
        REGISTRY = 'ghcr.io'
    }

    stages {
        stage('Installer') {
            steps {
                echo 'Installation des dependances Python...'
                sh '''
                    python3 -m venv venv
                    . venv/bin/activate
                    pip install --upgrade pip
                    pip install -r requirements.txt -r requirements-dev.txt
                '''
            }
        }

        stage('Entrainer') {
            steps {
                echo 'Entrainement du modele LightGBM...'
                sh '''
                    . venv/bin/activate
                    python entrainer_ci.py
                '''
            }
        }

        stage('Tests') {
            steps {
                echo 'Execution des tests...'
                sh '''
                    . venv/bin/activate
                    pytest test_ci.py -v --junitxml=rapport.xml
                '''
            }
            post {
                always {
                    junit 'rapport.xml'
                }
            }
        }

        stage('Image Docker') {
            steps {
                echo 'Construction de l image Docker...'
                sh '''
                    docker build -f Dockerfile.ci -t ${IMAGE_NAME}:${BUILD_NUMBER} .
                '''
            }
        }

        stage('Publier sur GHCR') {
            when {
                branch 'develop'
            }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'github-pat',
                    usernameVariable: 'GITHUB_USER',
                    passwordVariable: 'GITHUB_TOKEN'
                )]) {
                    sh '''
                        echo "$GITHUB_TOKEN" | docker login ghcr.io -u "$GITHUB_USER" --password-stdin

                        IMAGE=ghcr.io/darine-mnasri/mlops-house-price-prediction/house-price-api:jenkins-${BUILD_NUMBER}

                        docker tag ${IMAGE_NAME}:${BUILD_NUMBER} $IMAGE
                        docker push $IMAGE

                        docker logout ghcr.io
                    '''
                }
            }
        }
    }

    post {
        always {
            echo 'Pipeline Jenkins terminee.'
        }
    }
}
# machine-lab

WSL에서 바로 따라 할 수 있도록, 먼저 현재 Nix 설치 방법과 PyTorch·CUDA 패키지 상황을 확인하겠습니다.

`flake.nix`와 점검 스크립트 `check_env.py`를 만들었습니다. `flake.nix`는 nixos-26.11 기준으로 CPU·GPU 두 환경이 **평가(eval)되는 것까지 확인**했지만, 실제 빌드와 WSL GPU 실행은 확인하지 못했습니다.

## 0. WSL 준비

**Windows PowerShell**에서 실행합니다.
```powershell
wsl --update
wsl -l -v      # Ubuntu의 VERSION이 2인지 확인
```

**Ubuntu**에서 실행합니다.
```bash
sudo apt update && sudo apt install -y curl git
cat /etc/wsl.conf
```

`wsl.conf`에 아래 내용이 없으면 `sudo nano /etc/wsl.conf`로 추가하세요. 그다음 PowerShell에서 `wsl --shutdown`을 실행하고 Ubuntu를 다시 엽니다.
```ini
[boot]
systemd=true
```

## 1. Nix 설치 (flakes 포함)

NixOS 커뮤니티의 공식 설치 프로그램(현재 베타)을 사용합니다.
```bash
curl -sSfL https://artifacts.nixos.org/nix-installer | sh -s -- install --enable-flakes
```

터미널을 새로 열고 확인합니다.
```bash
nix --version
nix run nixpkgs#hello
```

## 2. 프로젝트 만들기

프로젝트는 `/mnt/c/...`가 아니라 **Linux 홈(`~`)** 에 두세요. 훨씬 빠릅니다.
```bash
mkdir -p ~/ml-lab && cd ~/ml-lab
explorer.exe .     # 열린 창에 받은 두 파일을 복사
git init
git add flake.nix check_env.py
```

⚠️ Git 저장소 안의 flake는 **`git add`하지 않은 파일을 보지 못합니다.** 처음에 가장 자주 막히는 부분입니다.

## 3. 환경 실행

**CPU 환경** (먼저 이것부터 권장):
```bash
nix develop
python check_env.py
```

**GPU 환경** (NVIDIA GPU가 있을 때):
```bash
nvidia-smi             # Ubuntu 안에서 GPU가 보여야 함
nix develop .#gpu
python check_env.py    # device가 cuda로 나오면 성공
```

GPU 사용 시 주의할 점입니다.
- NVIDIA 드라이버는 **Windows에만** 설치합니다. Ubuntu에는 설치하지 마세요.
- 이 환경은 CUDA 13.2용 PyTorch라서 최신 드라이버가 필요합니다. RTX 20 시리즈 이상을 권장하며, GTX 10 시리즈 이하는 CPU 환경을 쓰세요.
- 처음 실행할 때 수 GB를 내려받으므로 시간이 걸립니다.

처음 실행하면 `flake.lock`이 생깁니다. `git add flake.lock`으로 함께 관리하면 같은 버전을 재현할 수 있습니다.

## 4. 실습하기

```bash
jupyter lab --no-browser
```
출력된 `http://localhost:8888/...` 주소를 Windows 브라우저에서 열면 됩니다. 노트북에서 한글 그래프를 그리려면 `check_env.py`의 "한글 그래프" 부분에 있는 폰트 설정을 복사하세요 (`import os`, `matplotlib.font_manager as fm` 포함).

## 5. 편의 설정 (선택): direnv + VS Code

폴더에 들어가면 환경이 자동으로 켜지게 합니다.
```bash
nix profile add nixpkgs#direnv nixpkgs#nix-direnv
mkdir -p ~/.config/direnv
echo 'source $HOME/.nix-profile/share/nix-direnv/direnvrc' >> ~/.config/direnv/direnvrc
echo 'eval "$(direnv hook bash)"' >> ~/.bashrc
source ~/.bashrc

cd ~/ml-lab
echo "use flake" > .envrc      # GPU는 "use flake .#gpu"
echo ".direnv/" >> .gitignore
direnv allow
```

VS Code에는 **WSL**, **Python**, **Jupyter**, **direnv** 확장을 설치하고, Ubuntu에서 `code .`로 엽니다. 인터프리터는 `which python`으로 나온 경로를 선택하세요.

## 6. 관리 방법

| 하고 싶은 일 | 방법 |
|---|---|
| 라이브러리 추가 | `flake.nix`의 `common` 목록에 추가 후 다시 `nix develop` |
| 패키지 검색 | `nix search nixpkgs <이름>` |
| 버전 업데이트 | `nix flake update` |
| 디스크 정리 | `nix-collect-garbage -d` (이전 세대도 삭제됨) |

- 이 환경에서는 `pip install` 대신 `flake.nix`를 수정하는 방식을 씁니다.
- `pytorch-lightning`처럼 **PyTorch에 의존하는 라이브러리**를 GPU 환경에 추가하면 `torch`와 `torch-bin`이 충돌할 수 있습니다. 추가할 때 알려주시면 override 설정을 넣어 드릴게요.

GPU 모델을 알려주시면 GPU 설정이 맞는지도 확인해 드리겠습니다.
{
  description = "Python data science / ML / DL lab (WSL2 Ubuntu)";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.11";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true; # CUDA 라이브러리(비자유 라이선스)에 필요
      };

      # CPU/GPU 공통 패키지. 라이브러리는 여기에 추가합니다.
      common = ps: with ps; [
        # 데이터 분석
        numpy pandas polars scipy pyarrow openpyxl
        # 머신러닝 / 통계
        scikit-learn statsmodels xgboost
        # 시각화
        matplotlib seaborn plotly
        # 노트북 / 유틸
        jupyterlab ipykernel ipywidgets tqdm
      ];

      mkShell = { name, torchPkgs, extraHook ? "" }:
        pkgs.mkShell {
          inherit name;
          packages = [
            (pkgs.python3.withPackages (ps: common ps ++ torchPkgs ps))
            pkgs.ruff
          ];
          shellHook = ''
            # matplotlib 한글 폰트 위치
            export NANUM_FONT_DIR="${pkgs.nanum}/share/fonts"
            ${extraHook}
            echo "[${name}] $(python --version)"
          '';
        };
    in
    {
      devShells.${system} = {
        # nix develop        -> CPU 버전
        default = mkShell {
          name = "ml-cpu";
          torchPkgs = ps: [ ps.torch ps.torchvision ];
        };

        # nix develop .#gpu  -> NVIDIA GPU 버전 (PyTorch 공식 바이너리)
        gpu = mkShell {
          name = "ml-gpu";
          torchPkgs = ps: [ ps.torch-bin ps.torchvision-bin ];
          # WSL2에서는 Windows 드라이버가 제공하는 libcuda가 여기에 있음
          extraHook = ''
            export LD_LIBRARY_PATH="/usr/lib/wsl/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          '';
        };
      };
    };
}

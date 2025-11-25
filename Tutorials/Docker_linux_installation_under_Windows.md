---
title: Docker linux installation under Windows

---

# Docker linux installation under Windows 
---

Requirement:
- windows version: 10 or higher
- linux distribution: ubuntu 20.04 or higher


### step 0. Intall ubuntu in Windows

install ubuntu

Choice 1: with wsl (need to access to the internet)
```
wsl --install -d Ubuntu-20.04
```

or Choice 2: Offline
1. install Ubuntu offline
    2. [Downloading distributions](https://learn.microsoft.com/en-us/windows/wsl/install-manual#downloading-distributions)
```
# download using powershell

Invoke-WebRequest -Uri https://aka.ms/wslubuntu2004 -OutFile Ubuntu.appx -UseBasicParsing

or

curl.exe -L -o ubuntu-2004.appx https://aka.ms/wslubuntu2004
 
```
It will give you .appx file

Then,

```
Add-AppxPackage .\app_name.appx
```


### step 1. Install docker in ubuntu
---
(Inside ubuntu terminal)

Choice 1.: Install docker packages ([refer to installation guide here](https://docs.docker.com/engine/install/ubuntu/#install-using-the-repository))

a. Set up Docker's apt repository.
```
# Add Docker's official GPG key:
sudo apt-get update
sudo apt-get install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

# Add the repository to Apt sources:
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update

```

b. Install the Docker packages.
```
sudo apt-get install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

or Choice 2. (if you are offline): 

Download the source from here [docker dists](https://docs.docker.com/engine/install/ubuntu/#install-from-a-package)


FROM node:18-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci --silent
COPY . .
# CRA bakes REACT_APP_* in at build time, so they must be build args, not
# runtime env vars.
ARG REACT_APP_API_URL=/api/v1
ARG REACT_APP_WEBSOCKET_URL=/ws
ENV REACT_APP_API_URL=$REACT_APP_API_URL
ENV REACT_APP_WEBSOCKET_URL=$REACT_APP_WEBSOCKET_URL
RUN npm run build

FROM nginx:alpine
# The build used to `COPY nginx.conf ...` from this directory, but the only
# nginx config in the repo was `ngnix.conf` (typo) at the REPO ROOT — so the
# frontend image never built at all. The server block now lives here.
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/build /usr/share/nginx/html
# nginx:alpine listens on 80. The old file declared EXPOSE 3000 and
# docker-compose published 3000:3000, so nothing was reachable.
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
